"""Shared FastWAMFutureAntiCollapse mixin for A→S←A→V bridge variants."""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from fastwam.utils.logging_config import get_logger

from .yrc_action_spatial_attn_bridge import upgrade_mot_to_as_bridge
from .yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse import FastWAMFutureAntiCollapse

logger = get_logger(__name__)


class FastWAMFutureASBridgeBase(FastWAMFutureAntiCollapse):
    """AntiCollapse + MoT A→V→S bridge. Subclasses set `as_mode`."""

    as_mode: str = "none"

    def __init__(
        self,
        *args,
        loss_lambda_as_align: float = 0.1,
        as_bias_tau: float = 1.0,
        as_align_every_n_layers: int = 1,
        as_disable_action_to_spatial: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.loss_lambda_as_align = float(loss_lambda_as_align)
        self.as_bias_tau = float(as_bias_tau)
        self.as_align_every_n_layers = int(as_align_every_n_layers)
        self.as_disable_action_to_spatial = bool(as_disable_action_to_spatial)
        self._as_l2p: Optional[torch.Tensor] = None

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        loss_lambda_as_align = float(kwargs.pop("loss_lambda_as_align", 0.1))
        as_bias_tau = float(kwargs.pop("as_bias_tau", 1.0))
        as_align_every_n_layers = int(kwargs.pop("as_align_every_n_layers", 1))
        as_disable_action_to_spatial = bool(kwargs.pop("as_disable_action_to_spatial", False))
        as_mode = str(kwargs.pop("as_mode", cls.as_mode))

        model = super().from_wan22_pretrained(**kwargs)
        model.__class__ = cls
        model.as_mode = as_mode
        model.loss_lambda_as_align = loss_lambda_as_align
        model.as_bias_tau = as_bias_tau
        model.as_align_every_n_layers = as_align_every_n_layers
        model.as_disable_action_to_spatial = as_disable_action_to_spatial
        model._as_l2p = None
        upgrade_mot_to_as_bridge(
            model.mot,
            mode=as_mode if as_mode != "fuse" else "none",
            bias_tau=as_bias_tau,
            align_every_n_layers=as_align_every_n_layers,
            device=model.device,
            dtype=model.torch_dtype,
        )
        if as_mode == "fuse":
            model._install_fuse_proj()
        logger.info(
            "%s: as_mode=%s λ_align=%.4f bias_τ=%.3f disable_A→S=%s",
            cls.__name__,
            model.as_mode,
            model.loss_lambda_as_align,
            model.as_bias_tau,
            model.as_disable_action_to_spatial,
        )
        return model

    def _install_fuse_proj(self) -> None:
        if hasattr(self, "spatial_to_video") and self.spatial_to_video is not None:
            return
        in_dim = int(getattr(self.spatial_expert, "hidden_dim", 2048))
        out_dim = int(getattr(self.video_expert, "dim", getattr(self.video_expert, "hidden_dim", 3072)))
        proj = nn.Linear(in_dim, out_dim, bias=False)
        nn.init.zeros_(proj.weight)
        self.spatial_to_video = proj.to(device=self.device, dtype=self.torch_dtype)
        self.register_parameter(
            "fuse_gate",
            nn.Parameter(torch.tensor(0.1, device=self.device, dtype=self.torch_dtype)),
        )
        logger.info("ASFuse: spatial_to_video %d→%d (zero init) + fuse_gate", in_dim, out_dim)

    def build_attention_mask(
        self,
        video_seq_len: int,
        spatial_curr_seq_len: int,
        spatial_future_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
    ) -> torch.Tensor:
        mask = super().build_attention_mask(
            video_seq_len=video_seq_len,
            spatial_curr_seq_len=spatial_curr_seq_len,
            spatial_future_seq_len=spatial_future_seq_len,
            action_seq_len=action_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
        )
        if hasattr(self.mot, "set_as_layout"):
            self.mot.set_as_layout(
                video_len=video_seq_len,
                spatial_curr_len=spatial_curr_seq_len,
                spatial_future_len=spatial_future_seq_len,
                action_len=action_seq_len,
                first_frame_len=video_tokens_per_frame,
                latent_to_patch=self._as_l2p,
            )
        if self.as_disable_action_to_spatial or self.as_mode in {"bias", "route", "fuse"}:
            layout = self._compute_sequence_layout(
                video_seq_len, spatial_curr_seq_len, spatial_future_seq_len, action_seq_len
            )
            mask[layout.action, layout.spatial_curr] = False
        return mask

    def _encode_vggt_spatial(self, vggt_images: torch.Tensor, return_attn: bool = False):
        # Keep L2P for bridge variants (curr frame); do not let future encode overwrite.
        want_attn = return_attn or self.as_mode in {"align", "bias", "route", "fuse"}
        if not want_attn:
            return super()._encode_vggt_spatial(vggt_images, return_attn=False)
        latents, l2p, n_patches = super()._encode_vggt_spatial(vggt_images, return_attn=True)
        # training_loss encodes curr then future — lock first L2P of the step.
        if self._as_l2p is None:
            self._as_l2p = l2p
        if return_attn:
            return latents, l2p, n_patches
        return latents

    def _fuse_spatial_into_video_tokens(
        self,
        video_tokens: torch.Tensor,
        spatial_curr: torch.Tensor,
        tokens_per_frame: int,
    ) -> torch.Tensor:
        """Bind spatial_curr onto first-frame video tokens via L2P (or length interp)."""
        if not hasattr(self, "spatial_to_video"):
            self._install_fuse_proj()
        ff = min(int(tokens_per_frame), int(video_tokens.shape[1]))
        spat = self.spatial_to_video(spatial_curr)  # [B,M,Dv]
        l2p = self._as_l2p
        if l2p is not None:
            # patch feats: [B,N,Dv] = l2p^T @ spat  (l2p: B,M,N)
            l2p_n = l2p.float()
            if l2p_n.shape[-1] != ff:
                l2p_n = F.interpolate(l2p_n, size=ff, mode="linear", align_corners=False)
            l2p_n = l2p_n / l2p_n.sum(dim=1, keepdim=True).clamp_min(1e-8)
            patch = torch.einsum("bmn,bmd->bnd", l2p_n.to(dtype=spat.dtype), spat)
        else:
            patch = F.interpolate(
                spat.transpose(1, 2), size=ff, mode="linear", align_corners=False
            ).transpose(1, 2)
        out = video_tokens.clone()
        out[:, :ff] = out[:, :ff] + self.fuse_gate * patch
        return out

    def _prepare_as_layout(
        self,
        *,
        video_len: int,
        sc_len: int,
        sf_len: int,
        action_len: int,
        tokens_per_frame: int,
    ) -> None:
        if hasattr(self.mot, "set_as_layout"):
            self.mot.set_as_layout(
                video_len=video_len,
                spatial_curr_len=sc_len,
                spatial_future_len=sf_len,
                action_len=action_len,
                first_frame_len=tokens_per_frame,
                latent_to_patch=self._as_l2p,
            )

    def training_loss(self, sample, tiled: bool = False):
        # Replicate anticollapse path with bridge hooks (layout + optional fuse + align loss).
        self._as_l2p = None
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

        if self.as_mode == "fuse":
            video_tokens = self._fuse_spatial_into_video_tokens(
                video_tokens, spatial_curr, tokens_per_frame
            )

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

        self._prepare_as_layout(
            video_len=video_tokens.shape[1],
            sc_len=sc_len,
            sf_len=sf_len,
            action_len=action_tokens.shape[1],
            tokens_per_frame=tokens_per_frame,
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
            loss_spatial_future = loss_spatial_future + 0.5 * self._cosine_alignment_loss(
                pred_sf, spatial_future_gt.detach()
            )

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

        loss_as_align = video_tokens.new_zeros(())
        if self.as_mode == "align" and hasattr(self.mot, "pop_as_align_loss"):
            popped = self.mot.pop_as_align_loss()
            if popped is not None:
                loss_as_align = popped

        loss_total = (
            self.loss_lambda_video * loss_video
            + self.loss_lambda_action * loss_action
            + self.loss_lambda_spatial * loss_spatial_curr
            + self.loss_lambda_spatial_future * loss_spatial_future
            + self.loss_lambda_spatial_diversity * loss_spatial_diversity
            + self.loss_lambda_spatial_variance * loss_spatial_variance
            + self.loss_lambda_as_align * loss_as_align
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
            "loss_as_align": float((self.loss_lambda_as_align * loss_as_align).detach().item()),
            "metric_spatial_curr_offdiag_cos": curr_offdiag,
            "metric_spatial_future_offdiag_cos": fut_offdiag,
            "metric_spatial_curr_feat_std": curr_feat_std,
            "metric_as_mode": self.as_mode,
        }
        if hasattr(self.mot, "_as_last_metric"):
            loss_dict.update(getattr(self.mot, "_as_last_metric", {}) or {})
        return loss_total, loss_dict

    def load_checkpoint(self, path, optimizer=None):
        payload = torch.load(path, map_location=self.device)
        if "mot" in payload:
            missing, unexpected = self.mot.load_state_dict(payload["mot"], strict=False)
            if missing:
                logger.warning("%s mot missing keys: %d", self.__class__.__name__, len(missing))
            if unexpected:
                logger.warning("%s mot unexpected keys: %d", self.__class__.__name__, len(unexpected))
        else:
            raise ValueError(f"Checkpoint missing `mot` key: {path}")
        if "spatial_perceiver" in payload:
            self.spatial_perceiver.load_state_dict(payload["spatial_perceiver"], strict=False)
            self.spatial_perceiver.to(device=self.device, dtype=self.torch_dtype)
        if hasattr(self, "spatial_to_video") and "spatial_to_video" in payload:
            self.spatial_to_video.load_state_dict(payload["spatial_to_video"], strict=False)
        if hasattr(self, "fuse_gate") and "fuse_gate" in payload:
            with torch.no_grad():
                self.fuse_gate.copy_(payload["fuse_gate"].to(self.fuse_gate.device))
        if self.proprio_encoder is not None and "proprio_encoder" in payload:
            self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload
