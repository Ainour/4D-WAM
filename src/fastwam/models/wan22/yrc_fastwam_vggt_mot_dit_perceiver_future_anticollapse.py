"""
FastWAM MoT – spatial future prediction with anti-collapse safeguards.

Same architecture / masks as `FastWAMFuture` (shared Perceiver, action does not
attend future at infer). Training differences vs the original future model:

1. Flow target uses `spatial_future_gt.detach()` by default so the last-frame
   encode is a fixed prediction target (curr still gets gradients via MoT attn).
2. Drop the ill-posed `cosine(velocity, clean_gt)` term by default.
3. Add a diversity loss on `spatial_curr` (mean off-diagonal cosine) so the
   shared Perceiver cannot collapse all latents to one direction while still
   being shaped by the future-prediction auxiliary task.

Goal: keep a shared trainable Perceiver; use future prediction to enrich
`spatial_curr`, without the constant-latent shortcut.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import torch
import torch.nn.functional as F

from fastwam.utils.logging_config import get_logger

from .yrc_fastwam_vggt_mot_dit_perceiver_future import FastWAMFuture

logger = get_logger(__name__)


class FastWAMFutureAntiCollapse(FastWAMFuture):
    """`FastWAMFuture` with detach-GT flow + optional diversity regularizer."""

    def __init__(
        self,
        *args,
        loss_lambda_spatial_diversity: float = 0.1,
        detach_spatial_future_gt: bool = True,
        use_spatial_future_cosine: bool = False,
        loss_lambda_spatial_variance: float = 0.0,
        spatial_variance_target: float = 1.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.loss_lambda_spatial_diversity = float(loss_lambda_spatial_diversity)
        self.detach_spatial_future_gt = bool(detach_spatial_future_gt)
        self.use_spatial_future_cosine = bool(use_spatial_future_cosine)
        self.loss_lambda_spatial_variance = float(loss_lambda_spatial_variance)
        self.spatial_variance_target = float(spatial_variance_target)

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        loss_lambda_spatial_diversity = float(kwargs.pop("loss_lambda_spatial_diversity", 0.1))
        detach_spatial_future_gt = bool(kwargs.pop("detach_spatial_future_gt", True))
        use_spatial_future_cosine = bool(kwargs.pop("use_spatial_future_cosine", False))
        loss_lambda_spatial_variance = float(kwargs.pop("loss_lambda_spatial_variance", 0.0))
        spatial_variance_target = float(kwargs.pop("spatial_variance_target", 1.0))

        model = super().from_wan22_pretrained(**kwargs)
        # Parent constructs via `cls(...)` but only passes base kwargs; set extras here.
        model.loss_lambda_spatial_diversity = loss_lambda_spatial_diversity
        model.detach_spatial_future_gt = detach_spatial_future_gt
        model.use_spatial_future_cosine = use_spatial_future_cosine
        model.loss_lambda_spatial_variance = loss_lambda_spatial_variance
        model.spatial_variance_target = spatial_variance_target
        logger.info(
            "FastWAMFutureAntiCollapse: diversity_λ=%.4f variance_λ=%.4f "
            "detach_future_gt=%s future_cosine=%s",
            model.loss_lambda_spatial_diversity,
            model.loss_lambda_spatial_variance,
            model.detach_spatial_future_gt,
            model.use_spatial_future_cosine,
        )
        return model

    @staticmethod
    def _offdiag_cosine_mean(latents: torch.Tensor) -> torch.Tensor:
        """Mean pairwise cosine over latent tokens (exclude diagonal). latents: [B,M,D]."""
        x = F.normalize(latents.float(), dim=-1)
        sim = torch.matmul(x, x.transpose(-1, -2))  # [B,M,M]
        m = sim.shape[-1]
        if m <= 1:
            return latents.new_zeros(())
        eye = torch.eye(m, device=sim.device, dtype=torch.bool)
        return sim.masked_select(~eye.unsqueeze(0).expand_as(sim)).mean()

    @staticmethod
    def _latent_variance_hinge(latents: torch.Tensor, target_std: float) -> torch.Tensor:
        """Encourage per-dim std across tokens >= target_std (VICReg-style hinge)."""
        # std over token axis → [B, D]
        std = latents.float().std(dim=1, unbiased=False)
        return F.relu(float(target_std) - std).mean()

    def _spatial_future_anti_loss(
        self,
        *,
        noisy_spatial_future: torch.Tensor,
        pred_spatial_future_velocity: torch.Tensor,
        timestep_spatial: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Optional predicted-future regularizer hook; disabled for this baseline."""
        del noisy_spatial_future, timestep_spatial
        return pred_spatial_future_velocity.new_zeros((), dtype=torch.float32), {}

    def _fuse_geometry_streams(
        self,
        video_tokens: torch.Tensor,
        spatial_curr: torch.Tensor,
        tokens_per_frame: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Hook for geometry→video modulators. Default leaves both streams unchanged."""
        return video_tokens, spatial_curr

    def training_loss(self, sample, tiled: bool = False):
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
            batch_size=batch_size, device=self.device, dtype=input_latents.dtype
        )
        latents = self.train_video_scheduler.add_noise(input_latents, noise_video, timestep_video)
        target_video = self.train_video_scheduler.training_target(input_latents, noise_video, timestep_video)
        if inputs["first_frame_latents"] is not None:
            latents[:, :, 0:1] = inputs["first_frame_latents"]

        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size, device=self.device, dtype=action.dtype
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
        tokens_per_frame = int(video_pre["meta"]["tokens_per_frame"])

        vggt_images = sample["vggt_image_is_pad"].to(device=self.device, dtype=video_tokens.dtype)
        spatial_curr = self._encode_vggt_spatial(vggt_images[:, 0:1].contiguous())
        spatial_future_gt = self._encode_vggt_spatial(vggt_images[:, -1:].contiguous())

        # Optional geometry↔video modulators (GeoHAT / VGDP subclasses). Default: no-op.
        video_tokens, spatial_curr = self._fuse_geometry_streams(
            video_tokens, spatial_curr, tokens_per_frame
        )

        # Fixed prediction target: do not backprop flow MSE into last-frame encode.
        # Curr encode stays live so future queries can shape spatial_curr via MoT.
        sf_gt_flow = spatial_future_gt.detach() if self.detach_spatial_future_gt else spatial_future_gt

        noise_sf = torch.randn_like(sf_gt_flow)
        timestep_spatial = self.train_spatial_scheduler.sample_training_t(
            batch_size=batch_size, device=self.device, dtype=sf_gt_flow.dtype
        )
        noisy_spatial_future = self.train_spatial_scheduler.add_noise(
            sf_gt_flow, noise_sf, timestep_spatial
        )
        target_spatial_future = self.train_spatial_scheduler.training_target(
            sf_gt_flow, noise_sf, timestep_spatial
        )

        spatial_tokens = torch.cat([spatial_curr, noisy_spatial_future], dim=1)
        spatial_pre = self.spatial_expert.pre_dit(
            spatial_tokens,
            context=context,
            context_mask=context_mask,
        )
        sc_len = spatial_curr.shape[1]
        sf_len = noisy_spatial_future.shape[1]

        attention_mask = self.build_attention_mask(
            video_seq_len=video_tokens.shape[1],
            spatial_curr_seq_len=sc_len,
            spatial_future_seq_len=sf_len,
            action_seq_len=action_tokens.shape[1],
            video_tokens_per_frame=tokens_per_frame,
            device=video_tokens.device,
        )

        tokens_out = self.mot(
            embeds_all={
                "video": video_tokens,
                "spatial": spatial_tokens,
                "action": action_tokens,
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "spatial": spatial_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {"context": video_pre["context"], "mask": video_pre["context_mask"]},
                "spatial": self._spatial_context_payload(spatial_pre),
                "action": {"context": action_pre["context"], "mask": action_pre["context_mask"]},
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "spatial": spatial_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        spatial_out = tokens_out["spatial"]
        pred_sc = spatial_out[:, :sc_len]
        pred_sf = spatial_out[:, sc_len:]
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)

        include_initial = inputs["first_frame_latents"] is None
        if inputs["first_frame_latents"] is not None:
            pred_video = pred_video[:, :, 1:]
            target_video = target_video[:, :, 1:]

        loss_video_per_sample = self._compute_video_loss_per_sample(
            pred_video=pred_video,
            target_video=target_video,
            image_is_pad=image_is_pad,
            include_initial_video_step=include_initial,
        )
        video_weight = self.train_video_scheduler.training_weight(timestep_video).to(
            loss_video_per_sample.device, dtype=loss_video_per_sample.dtype
        )
        loss_video = (loss_video_per_sample * video_weight).mean()

        loss_spatial_curr = self._cosine_alignment_loss(pred_sc, spatial_curr)

        loss_spatial_future = F.mse_loss(pred_sf.float(), target_spatial_future.float())
        if self.use_spatial_future_cosine:
            # Optional legacy term (off by default): cosine(velocity, clean GT) is ill-posed.
            loss_spatial_future = loss_spatial_future + 0.5 * self._cosine_alignment_loss(
                pred_sf, spatial_future_gt.detach()
            )

        loss_spatial_future_anti, spatial_future_anti_metrics = (
            self._spatial_future_anti_loss(
                noisy_spatial_future=noisy_spatial_future,
                pred_spatial_future_velocity=pred_sf,
                timestep_spatial=timestep_spatial,
            )
        )

        # Anti-collapse on the representation we care about at infer time.
        loss_spatial_diversity = self._offdiag_cosine_mean(spatial_curr)
        loss_spatial_variance = self._latent_variance_hinge(
            spatial_curr, target_std=self.spatial_variance_target
        )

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

        loss_total = (
            self.loss_lambda_video * loss_video
            + self.loss_lambda_action * loss_action
            + self.loss_lambda_spatial * loss_spatial_curr
            + self.loss_lambda_spatial_future * loss_spatial_future
            + self.loss_lambda_spatial_diversity * loss_spatial_diversity
            + self.loss_lambda_spatial_variance * loss_spatial_variance
            + loss_spatial_future_anti
        )

        with torch.no_grad():
            curr_offdiag = float(self._offdiag_cosine_mean(spatial_curr).item())
            fut_offdiag = float(self._offdiag_cosine_mean(spatial_future_gt).item())
            curr_feat_std = float(spatial_curr.float().std(dim=1, unbiased=False).mean().item())

        loss_dict = {
            "loss_video": float((self.loss_lambda_video * loss_video).detach().item()),
            "loss_action": float((self.loss_lambda_action * loss_action).detach().item()),
            "loss_spatial_curr": float((self.loss_lambda_spatial * loss_spatial_curr).detach().item()),
            "loss_spatial_future": float(
                (self.loss_lambda_spatial_future * loss_spatial_future).detach().item()
            ),
            "loss_spatial_diversity": float(
                (self.loss_lambda_spatial_diversity * loss_spatial_diversity).detach().item()
            ),
            "loss_spatial_variance": float(
                (self.loss_lambda_spatial_variance * loss_spatial_variance).detach().item()
            ),
            # Unweighted diagnostics (collapse watch)
            "metric_spatial_curr_offdiag_cos": curr_offdiag,
            "metric_spatial_future_offdiag_cos": fut_offdiag,
            "metric_spatial_curr_feat_std": curr_feat_std,
        }
        loss_dict.update(spatial_future_anti_metrics)
        return loss_total, loss_dict
