"""Future-visual spotlight on FastWAMFutureAntiCollapse.

Uses future−current VAE latent difference (clean image change) to reweight
first-frame video tokens so action→video keys are amplified where the scene
will move. A small student MLP is distilled for action-only infer (no future
frames available).
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import torch
import torch.nn as nn

from fastwam.utils.logging_config import get_logger

from .yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse import FastWAMFutureAntiCollapse
from .yrc_future_visual_spotlight import FutureVisualSpotlight

logger = get_logger(__name__)


class FastWAMFutureVisualSpotlight(FastWAMFutureAntiCollapse):
    """AntiCollapse + future-image spotlight on first-frame video tokens."""

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        spotlight_lambda = float(kwargs.pop("spotlight_lambda", 0.5))
        spotlight_tau = float(kwargs.pop("spotlight_tau", 0.5))
        spotlight_topk = int(kwargs.pop("spotlight_topk", 32))
        spotlight_border_dampen = float(kwargs.pop("spotlight_border_dampen", 0.1))
        spotlight_hidden = int(kwargs.pop("spotlight_hidden", 256))
        spotlight_use_student = bool(kwargs.pop("spotlight_use_student", True))
        loss_lambda_spotlight = float(kwargs.pop("loss_lambda_spotlight", 0.1))
        # If True, train forward also uses student weights (closer train/infer match).
        spotlight_train_with_student = bool(kwargs.pop("spotlight_train_with_student", False))

        model = super().from_wan22_pretrained(**kwargs)
        model.__class__ = cls
        video_dim = int(
            getattr(model.video_expert, "dim", getattr(model.video_expert, "hidden_dim", 3072))
        )
        spot = FutureVisualSpotlight(
            video_dim=video_dim,
            hidden=spotlight_hidden,
            lambda_scale=spotlight_lambda,
            tau=spotlight_tau,
            topk=spotlight_topk,
            border_dampen=spotlight_border_dampen,
            use_student=spotlight_use_student,
        ).to(device=model.device, dtype=model.torch_dtype)
        model._install_spotlight(spot)
        model.loss_lambda_spotlight = loss_lambda_spotlight
        model.spotlight_train_with_student = spotlight_train_with_student
        logger.info(
            "FastWAMFutureVisualSpotlight: λ=%.3f tau=%.3f topk=%d border_dampen=%.3f "
            "student=%s distill_λ=%.3f train_with_student=%s",
            spotlight_lambda,
            spotlight_tau,
            spotlight_topk,
            spotlight_border_dampen,
            spotlight_use_student,
            loss_lambda_spotlight,
            spotlight_train_with_student,
        )
        return model

    def _install_spotlight(self, module: nn.Module) -> None:
        existing = getattr(self, "future_visual_spotlight", None)
        if existing is not None and not isinstance(existing, nn.Module):
            delattr(self, "future_visual_spotlight")
        elif "future_visual_spotlight" in self._modules:
            del self._modules["future_visual_spotlight"]
        self.add_module("future_visual_spotlight", module)

    def _apply_future_visual_spotlight(
        self,
        video_tokens: torch.Tensor,
        tokens_per_frame: int,
        *,
        input_latents: Optional[torch.Tensor] = None,
        grid_hw: Optional[Tuple[int, int]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        spot: FutureVisualSpotlight = getattr(self, "future_visual_spotlight", None)
        if spot is None:
            return video_tokens, None

        tpf = int(tokens_per_frame)
        # Teacher from clean VAE latents when available (preferred).
        if input_latents is not None and grid_hw is not None and input_latents.shape[2] >= 2:
            with torch.no_grad():
                teacher_w = spot.teacher_from_latents(input_latents, grid_hw)
        else:
            with torch.no_grad():
                teacher_w = spot.teacher_from_token_diff(video_tokens, tpf, grid_hw=grid_hw)

        aux = None
        apply_w = teacher_w
        if spot.use_student and spot.student is not None:
            first = video_tokens[:, : min(tpf, video_tokens.shape[1])]
            # Student sees stop-grad first-frame tokens (matches infer_action).
            student_w = spot.predict_from_first_frame(first.detach(), grid_hw=grid_hw)
            if self.training and float(getattr(self, "loss_lambda_spotlight", 0.0)) > 0:
                aux = float(self.loss_lambda_spotlight) * FutureVisualSpotlight.distillation_loss(
                    student_w, teacher_w.detach()
                )
            if bool(getattr(self, "spotlight_train_with_student", False)):
                apply_w = student_w

        video_tokens = spot.reweight_tokens(video_tokens, apply_w.detach(), tpf)
        return video_tokens, aux

    @torch.no_grad()
    def _predict_joint_noise(
        self,
        latents_video: torch.Tensor,
        latents_action: torch.Tensor,
        latents_spatial_future: torch.Tensor,
        spatial_curr: torch.Tensor,
        timestep_video: torch.Tensor,
        timestep_action: torch.Tensor,
        timestep_spatial: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
        gt_action: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        spatial_tokens = torch.cat([spatial_curr, latents_spatial_future], dim=1)
        _ = timestep_spatial
        spatial_pre = self.spatial_expert.pre_dit(
            spatial_tokens,
            context=context,
            context_mask=context_mask,
        )

        tpf = int(video_pre["meta"]["tokens_per_frame"])
        grid = video_pre["meta"].get("grid_size", None)
        grid_hw = (int(grid[1]), int(grid[2])) if grid is not None else None
        video_tokens = video_pre["tokens"]
        # Optional geo fuse (no-op unless subclassed further).
        video_tokens, spatial_curr_fused = self._fuse_geometry_streams(
            video_tokens, spatial_curr, tpf
        )
        if spatial_curr_fused is not spatial_curr:
            spatial_curr = spatial_curr_fused
            spatial_tokens = torch.cat([spatial_curr, latents_spatial_future], dim=1)

        spot: FutureVisualSpotlight = getattr(self, "future_visual_spotlight", None)
        if spot is not None and latents_video.shape[2] >= 2 and grid_hw is not None:
            w = spot.teacher_from_latents(latents_video, grid_hw)
            video_tokens = spot.reweight_tokens(video_tokens, w, tpf)

        sc_len = spatial_curr.shape[1]
        sf_len = latents_spatial_future.shape[1]
        attention_mask = self.build_attention_mask(
            video_seq_len=video_tokens.shape[1],
            spatial_curr_seq_len=sc_len,
            spatial_future_seq_len=sf_len,
            action_seq_len=action_pre["tokens"].shape[1],
            video_tokens_per_frame=tpf,
            device=video_tokens.device,
        )

        tokens_out = self.mot(
            embeds_all={
                "video": video_tokens,
                "spatial": spatial_tokens,
                "action": action_pre["tokens"],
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
        pred_sf = tokens_out["spatial"][:, sc_len:]
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        return pred_video, pred_action, pred_sf

    def infer_action(self, *args, **kwargs) -> dict[str, Any]:
        """Apply student spotlight on first-frame video tokens before KV prefill."""
        spot: FutureVisualSpotlight = getattr(self, "future_visual_spotlight", None)
        if spot is None:
            return super().infer_action(*args, **kwargs)

        mot = self.mot
        orig = mot.prefill_video_spatial_cache

        def _prefill(
            video_tokens: torch.Tensor,
            video_freqs: torch.Tensor,
            video_t_mod: torch.Tensor,
            video_context_payload: Optional[dict],
            spatial_tokens: torch.Tensor,
            spatial_freqs: torch.Tensor,
            spatial_t_mod: torch.Tensor,
            video_spatial_attention_mask: torch.Tensor,
            spatial_context_payload: Optional[dict] = None,
        ):
            ff = int(video_tokens.shape[1])  # action infer: first-frame only
            # Prefer student; fall back to uniform if disabled.
            if spot.use_student and spot.student is not None:
                # grid unknown here; skip border dampen (grid_hw=None).
                w = spot.predict_from_first_frame(video_tokens, grid_hw=None)
            else:
                w = video_tokens.new_full((video_tokens.shape[0], ff), 1.0 / max(ff, 1))
            video_tokens = spot.reweight_tokens(video_tokens, w, ff)
            return orig(
                video_tokens=video_tokens,
                video_freqs=video_freqs,
                video_t_mod=video_t_mod,
                video_context_payload=video_context_payload,
                spatial_tokens=spatial_tokens,
                spatial_freqs=spatial_freqs,
                spatial_t_mod=spatial_t_mod,
                video_spatial_attention_mask=video_spatial_attention_mask,
                spatial_context_payload=spatial_context_payload,
            )

        mot.prefill_video_spatial_cache = _prefill  # type: ignore[method-assign]
        try:
            return super().infer_action(*args, **kwargs)
        finally:
            mot.prefill_video_spatial_cache = orig  # type: ignore[method-assign]

    def save_checkpoint(self, path, optimizer=None, step=None):
        payload = {
            "mot": self.mot.state_dict(),
            "spatial_perceiver": self.spatial_perceiver.state_dict(),
            "step": step,
            "torch_dtype": str(self.torch_dtype),
        }
        spot = getattr(self, "future_visual_spotlight", None)
        if spot is not None:
            payload["future_visual_spotlight"] = spot.state_dict()
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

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
        spot = getattr(self, "future_visual_spotlight", None)
        if spot is not None and "future_visual_spotlight" in payload:
            missing, unexpected = spot.load_state_dict(
                payload["future_visual_spotlight"], strict=False
            )
            if missing:
                logger.warning("future_visual_spotlight missing keys: %d", len(missing))
            if unexpected:
                logger.warning("future_visual_spotlight unexpected keys: %d", len(unexpected))
            spot.to(device=self.device, dtype=self.torch_dtype)
        elif spot is not None:
            logger.warning("Checkpoint has no `future_visual_spotlight`; keeping current params.")
        if self.proprio_encoder is not None and "proprio_encoder" in payload:
            self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload
