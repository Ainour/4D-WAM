"""
FastWAM MoT variant – simplified spatial + 4 action experts.

MoT streams:
  video   : full video latent tokens (causal self-attn)
  spatial : [vision_query | spatial_curr | spatial_future] processed by ONE SpatialDiT
            - vision_query   : compressed first-frame video tokens, attends self + video
            - spatial_curr   : current-frame VGGT (perceiver), attends self only
            - spatial_future : future-frame VGGT + flow noise, attends self + video

Action experts (all ActionDiT, distinguished by type embed + attention + target):
  action_abs    : absolute joint pose, attends first-frame video + spatial_curr  (original)
  action_query  : absolute pose, attends vision_query + spatial_curr
  action_global : absolute pose, attends all video + spatial_future segment
  action_delta  : delta pose w.r.t. first-frame proprio, attends first-frame video + spatial_curr

Delta action must come from `sample["delta_action"]`, computed in the data
processor before separate action/state normalization (see FastWAMProcessor.emit_delta_action).
Do NOT subtract normalized proprio from normalized action.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from fastwam.utils.logging_config import get_logger

from .action_dit import ActionDiT
from .helpers.loader import load_wan22_ti2v_5b_components
from .yrc_mot import MoT
from .schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from .yrc_spatial_dit import SpatialDiT
from vggt_omega.models import VGGTOmega as VGGT
from .yrc_spatial_perceiver import SpatialPerceiverResampler

logger = get_logger(__name__)

ACTION_EXPERT_NAMES = ("action_abs", "action_query", "action_global", "action_delta")


@dataclass(frozen=True)
class MoTSequenceLayout:
    video: slice
    spatial: slice
    vision_query: slice
    spatial_curr: slice
    spatial_future: slice
    action_abs: slice
    action_query: slice
    action_global: slice
    action_delta: slice

    @property
    def total_len(self) -> int:
        return self.action_delta.stop


def _slice_range(start: int, length: int) -> tuple[int, slice]:
    end = start + length
    return end, slice(start, end)


class FastWAMFuture(torch.nn.Module):
    def __init__(
        self,
        video_expert,
        action_experts: nn.ModuleDict,
        spatial_expert: SpatialDiT,
        vggt: VGGT,
        spatial_perceiver: SpatialPerceiverResampler,
        vision_query_perceiver: SpatialPerceiverResampler,
        video_query_proj: nn.Linear,
        mot: MoT,
        action_type_embeds: nn.ParameterDict,
        vae,
        text_encoder=None,
        tokenizer=None,
        text_dim: Optional[int] = None,
        proprio_dim: Optional[int] = None,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        spatial_train_shift: float = 5.0,
        spatial_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        loss_lambda_spatial: float = 1.0,
        loss_lambda_spatial_future: float = 1.0,
        loss_lambda_vision_query: float = 0.5,
        loss_lambda_action_diversity: float = 0.1,
    ):
        super().__init__()
        self.video_expert = video_expert
        self.action_experts = action_experts
        self.action_expert = action_experts["action_abs"]
        self.spatial_expert = spatial_expert
        self.vggt = vggt
        self.mot = mot
        self.spatial_perceiver = spatial_perceiver
        self.vision_query_perceiver = vision_query_perceiver
        self.video_query_proj = video_query_proj
        self.action_type_embeds = action_type_embeds
        self.dit = self.mot

        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        if text_dim is None:
            if self.text_encoder is None:
                raise ValueError("`text_dim` is required when `text_encoder` is not loaded.")
            text_dim = int(self.text_encoder.dim)
        self.text_dim = int(text_dim)
        self.proprio_dim = None if proprio_dim is None else int(proprio_dim)
        if self.proprio_dim is not None:
            self.proprio_encoder = nn.Linear(self.proprio_dim, self.text_dim).to(torch_dtype)
        else:
            self.proprio_encoder = None

        self.train_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps, shift=video_train_shift
        )
        self.infer_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps, shift=video_infer_shift
        )
        self.train_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps, shift=action_train_shift
        )
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps, shift=action_infer_shift
        )
        self.train_spatial_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=spatial_num_train_timesteps, shift=spatial_train_shift
        )
        self.train_scheduler = self.train_video_scheduler
        self.infer_scheduler = self.infer_video_scheduler

        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.loss_lambda_video = float(loss_lambda_video)
        self.loss_lambda_action = float(loss_lambda_action)
        self.loss_lambda_spatial = float(loss_lambda_spatial)
        self.loss_lambda_spatial_future = float(loss_lambda_spatial_future)
        self.loss_lambda_vision_query = float(loss_lambda_vision_query)
        self.loss_lambda_action_diversity = float(loss_lambda_action_diversity)
        self.to(self.device)

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        device = kwargs.get("device", "cuda")
        torch_dtype = kwargs.get("torch_dtype", torch.bfloat16)
        video_dit_config = kwargs.get("video_dit_config")
        action_dit_config = kwargs.get("action_dit_config")
        spatial_dit_config = kwargs.get("spatial_dit_config")
        if video_dit_config is None or spatial_dit_config is None:
            raise ValueError("`video_dit_config` and `spatial_dit_config` are required.")

        components = load_wan22_ti2v_5b_components(
            device=device,
            torch_dtype=torch_dtype,
            model_id=kwargs.get("model_id", "Wan-AI/Wan2.2-TI2V-5B"),
            tokenizer_model_id=kwargs.get("tokenizer_model_id", "Wan-AI/Wan2.1-T2V-1.3B"),
            tokenizer_max_len=kwargs.get("tokenizer_max_len", 512),
            redirect_common_files=kwargs.get("redirect_common_files", True),
            dit_config=video_dit_config,
            skip_dit_load_from_pretrain=kwargs.get("skip_dit_load_from_pretrain", False),
            load_text_encoder=kwargs.get("load_text_encoder", True),
        )

        video_expert = components.dit
        action_abs = ActionDiT.from_pretrained(
            action_dit_config=action_dit_config,
            action_dit_pretrained_path=kwargs.get("action_dit_pretrained_path"),
            skip_dit_load_from_pretrain=kwargs.get("skip_dit_load_from_pretrain", False),
            device=device,
            torch_dtype=torch_dtype,
        )
        action_experts = nn.ModuleDict()
        action_type_embeds = nn.ParameterDict()
        for name in ACTION_EXPERT_NAMES:
            if name == "action_abs":
                expert = action_abs
            else:
                expert = ActionDiT(**action_dit_config).to(device=device, dtype=torch_dtype)
                expert.load_state_dict(action_abs.state_dict(), strict=True)
            action_experts[name] = expert
            action_type_embeds[name] = nn.Parameter(
                torch.randn(1, 1, int(action_dit_config["hidden_dim"])) * 0.02
            )

        spatial_expert = SpatialDiT(
            hidden_dim=spatial_dit_config["hidden_dim"],
            ffn_dim=spatial_dit_config["ffn_dim"],
            eps=spatial_dit_config["eps"],
            num_heads=spatial_dit_config["num_heads"],
            attn_head_dim=spatial_dit_config["attn_head_dim"],
            num_layers=spatial_dit_config["num_layers"],
        ).to(device=device, dtype=torch_dtype)

        vggt_pretrained_path = kwargs.get("vggt_pretrained_path")
        vggt = VGGT().eval()
        vggt.load_state_dict(torch.load(vggt_pretrained_path, map_location="cpu"))
        for param in vggt.parameters():
            param.requires_grad = False

        spatial_feature_dim = kwargs.get("spatial_feature_dim", 2048)
        spatial_perceiver = SpatialPerceiverResampler(
            dim=spatial_feature_dim,
            depth=kwargs.get("spatial_perceiver_depth", 6),
            dim_head=kwargs.get("spatial_perceiver_dim_head", 64),
            heads=kwargs.get("spatial_perceiver_heads", 8),
            num_latents=kwargs.get("spatial_perceiver_num_latents", 64),
            ff_mult=4,
        )
        vision_query_perceiver = SpatialPerceiverResampler(
            dim=spatial_feature_dim,
            depth=kwargs.get("vision_query_perceiver_depth", 4),
            dim_head=kwargs.get("vision_query_perceiver_dim_head", 64),
            heads=kwargs.get("vision_query_perceiver_heads", 8),
            num_latents=kwargs.get("vision_query_num_latents", 32),
            ff_mult=4,
        )
        video_query_proj = nn.Linear(kwargs.get("video_hidden_dim", 3072), spatial_feature_dim)

        mot = MoT(
            mixtures={
                "video": video_expert,
                "spatial": spatial_expert,
                **{name: action_experts[name] for name in ACTION_EXPERT_NAMES},
            },
            mot_checkpoint_mixed_attn=kwargs.get("mot_checkpoint_mixed_attn", True),
        )

        model = cls(
            video_expert=video_expert,
            action_experts=action_experts,
            spatial_expert=spatial_expert,
            vggt=vggt,
            spatial_perceiver=spatial_perceiver,
            vision_query_perceiver=vision_query_perceiver,
            video_query_proj=video_query_proj,
            mot=mot,
            action_type_embeds=action_type_embeds,
            vae=components.vae,
            text_encoder=components.text_encoder,
            tokenizer=components.tokenizer,
            text_dim=int(video_dit_config["text_dim"]),
            proprio_dim=kwargs.get("proprio_dim"),
            device=device,
            torch_dtype=torch_dtype,
            video_train_shift=kwargs.get("video_train_shift", 5.0),
            video_infer_shift=kwargs.get("video_infer_shift", 5.0),
            video_num_train_timesteps=kwargs.get("video_num_train_timesteps", 1000),
            action_train_shift=kwargs.get("action_train_shift", 5.0),
            action_infer_shift=kwargs.get("action_infer_shift", 5.0),
            action_num_train_timesteps=kwargs.get("action_num_train_timesteps", 1000),
            spatial_train_shift=kwargs.get("spatial_train_shift", 5.0),
            spatial_num_train_timesteps=kwargs.get("spatial_num_train_timesteps", 1000),
            loss_lambda_video=kwargs.get("loss_lambda_video", 1.0),
            loss_lambda_action=kwargs.get("loss_lambda_action", 1.0),
            loss_lambda_spatial=kwargs.get("loss_lambda_spatial", 1.0),
            loss_lambda_spatial_future=kwargs.get("loss_lambda_spatial_future", 1.0),
            loss_lambda_vision_query=kwargs.get("loss_lambda_vision_query", 0.5),
            loss_lambda_action_diversity=kwargs.get("loss_lambda_action_diversity", 0.1),
        )
        model.model_paths = {
            "video_dit": components.dit_path,
            "vae": components.vae_path,
            "text_encoder": components.text_encoder_path,
            "tokenizer": components.tokenizer_path,
            "action_dit_backbone": kwargs.get("action_dit_pretrained_path"),
        }
        return model

    @staticmethod
    def _compute_sequence_layout(
        video_seq_len: int,
        vision_query_seq_len: int,
        spatial_curr_seq_len: int,
        spatial_future_seq_len: int,
        action_seq_len: int,
    ) -> MoTSequenceLayout:
        offset = 0
        offset, video = _slice_range(offset, video_seq_len)
        spatial_len = vision_query_seq_len + spatial_curr_seq_len + spatial_future_seq_len
        spatial_start = offset
        offset, spatial = _slice_range(offset, spatial_len)
        offset, action_abs = _slice_range(offset, action_seq_len)
        offset, action_query = _slice_range(offset, action_seq_len)
        offset, action_global = _slice_range(offset, action_seq_len)
        offset, action_delta = _slice_range(offset, action_seq_len)

        vq0 = spatial_start
        sc0 = spatial_start + vision_query_seq_len
        sf0 = spatial_start + vision_query_seq_len + spatial_curr_seq_len
        return MoTSequenceLayout(
            video=video,
            spatial=spatial,
            vision_query=slice(vq0, sc0),
            spatial_curr=slice(sc0, sf0),
            spatial_future=slice(sf0, spatial.stop),
            action_abs=action_abs,
            action_query=action_query,
            action_global=action_global,
            action_delta=action_delta,
        )

    @torch.no_grad()
    def build_attention_mask(
        self,
        video_seq_len: int,
        vision_query_seq_len: int,
        spatial_curr_seq_len: int,
        spatial_future_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
    ) -> torch.Tensor:
        """All interaction rules in one place."""
        layout = self._compute_sequence_layout(
            video_seq_len, vision_query_seq_len, spatial_curr_seq_len,
            spatial_future_seq_len, action_seq_len,
        )
        mask = torch.zeros((layout.total_len, layout.total_len), dtype=torch.bool, device=device)

        mask[layout.video, layout.video] = self.video_expert.build_video_to_video_mask(
            video_seq_len=video_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
        )

        first_frame_tokens = min(video_tokens_per_frame, video_seq_len)
        first_video = slice(layout.video.start, layout.video.start + first_frame_tokens)

        # vision_query: self + video
        mask[layout.vision_query, layout.vision_query] = True
        mask[layout.vision_query, layout.video] = True

        # spatial_curr: self only
        mask[layout.spatial_curr, layout.spatial_curr] = True

        # spatial_future: self + video
        mask[layout.spatial_future, layout.spatial_future] = True
        mask[layout.spatial_future, layout.video] = True

        # action_abs: self + first-frame video + spatial_curr (original)
        mask[layout.action_abs, layout.action_abs] = True
        mask[layout.action_abs, first_video] = True
        mask[layout.action_abs, layout.spatial_curr] = True

        # action_query: self + vision_query + spatial_curr
        mask[layout.action_query, layout.action_query] = True
        mask[layout.action_query, layout.vision_query] = True
        mask[layout.action_query, layout.spatial_curr] = True

        # action_global: self + all video + spatial_future
        mask[layout.action_global, layout.action_global] = True
        mask[layout.action_global, layout.video] = True
        mask[layout.action_global, layout.spatial_future] = True

        # action_delta: self + first-frame video + spatial_curr
        mask[layout.action_delta, layout.action_delta] = True
        mask[layout.action_delta, first_video] = True
        mask[layout.action_delta, layout.spatial_curr] = True

        return mask

    def _encode_vggt_spatial(self, vggt_images: torch.Tensor) -> torch.Tensor:
        aggregated_tokens_list, ps_idx = self.vggt.aggregator(vggt_images)
        spatial_raw = aggregated_tokens_list[-1][:, 0, ps_idx:, :]
        return self.spatial_perceiver(spatial_raw)

    def _build_vision_query_from_video(
        self, video_tokens: torch.Tensor, first_frame_token_len: int
    ) -> torch.Tensor:
        first_frame_tokens = video_tokens[:, :first_frame_token_len, :]
        projected = self.video_query_proj(first_frame_tokens)
        return self.vision_query_perceiver(projected)

    @staticmethod
    def _cosine_alignment_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_n = F.normalize(pred.float(), dim=-1)
        target_n = F.normalize(target.float(), dim=-1)
        return (1.0 - (pred_n * target_n).sum(dim=-1)).mean()

    def _compute_action_loss(
        self,
        pred_action: torch.Tensor,
        target_action: torch.Tensor,
        action_is_pad: Optional[torch.Tensor],
    ) -> torch.Tensor:
        loss_token = F.mse_loss(pred_action.float(), target_action.float(), reduction="none").mean(dim=2)
        if action_is_pad is None:
            return loss_token.mean(dim=1)
        valid = (~action_is_pad).to(dtype=loss_token.dtype)
        valid_sum = valid.sum(dim=1).clamp(min=1.0)
        return (loss_token * valid).sum(dim=1) / valid_sum

    def _compute_action_diversity_loss(self, pred_actions: dict[str, torch.Tensor]) -> torch.Tensor:
        pooled = [F.normalize(v.float().mean(dim=1), dim=-1) for v in pred_actions.values()]
        loss = torch.zeros((), device=pooled[0].device, dtype=pooled[0].dtype)
        count = 0
        for i in range(len(pooled)):
            for j in range(i + 1, len(pooled)):
                loss = loss + (pooled[i] * pooled[j]).sum(dim=-1).abs().mean()
                count += 1
        return loss / max(count, 1)

    @torch.no_grad()
    def _encode_video_latents(self, video_tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        return self.vae.encode(video_tensor, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)

    def _append_proprio_to_context(self, context, context_mask, proprio):
        if self.proprio_encoder is None or proprio is None:
            return context, context_mask
        proprio_token = self.proprio_encoder(proprio.to(device=self.device, dtype=context.dtype).unsqueeze(1))
        proprio_mask = torch.ones((context_mask.shape[0], 1), dtype=torch.bool, device=context_mask.device)
        return torch.cat([context, proprio_token], dim=1), torch.cat([context_mask, proprio_mask], dim=1)

    def build_inputs(self, sample, tiled: bool = False):
        video = sample["video"]
        context = sample["context"]
        context_mask = sample["context_mask"]
        proprio = sample.get("proprio")
        if video.shape[2] <= 1:
            raise ValueError("Need T > 1 for future-spatial training.")

        input_video = video.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        input_latents = self._encode_video_latents(input_video, tiled=tiled)

        first_frame_latents = None
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))
        if fuse_flag:
            first_frame_latents = input_latents[:, :, 0:1]

        context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)

        proprio_full = None
        if proprio is not None:
            proprio_full = proprio.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            if self.proprio_encoder is not None:
                context, context_mask = self._append_proprio_to_context(
                    context, context_mask, proprio_full[:, 0, :]
                )

        action = sample["action"].to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        if "delta_action" not in sample:
            raise ValueError(
                "Missing `sample['delta_action']`. Enable `emit_delta_action=true` in the data processor "
                "(FastWAMProcessor) so delta is computed in raw space before action/state normalization."
            )
        delta_action = sample["delta_action"].to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        action_is_pad = sample.get("action_is_pad")
        image_is_pad = sample.get("image_is_pad")
        if action_is_pad is not None:
            action_is_pad = action_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if image_is_pad is not None:
            image_is_pad = image_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)

        return {
            "context": context,
            "context_mask": context_mask,
            "input_latents": input_latents,
            "first_frame_latents": first_frame_latents,
            "fuse_vae_embedding_in_latents": fuse_flag,
            "action": action,
            "delta_action": delta_action,
            "action_is_pad": action_is_pad,
            "image_is_pad": image_is_pad,
        }

    def _compute_video_loss_per_sample(self, pred_video, target_video, image_is_pad, include_initial_video_step):
        video_loss_token = F.mse_loss(pred_video.float(), target_video.float(), reduction="none").mean(dim=(1, 3, 4))
        if image_is_pad is None:
            return video_loss_token.mean(dim=1)
        temporal_factor = int(self.vae.temporal_downsample_factor)
        tail_is_pad = image_is_pad[:, 1:]
        latent_tail_is_pad = tail_is_pad.view(image_is_pad.shape[0], -1, temporal_factor).all(dim=2)
        video_is_pad = (
            torch.cat([image_is_pad[:, :1], latent_tail_is_pad], dim=1)
            if include_initial_video_step else latent_tail_is_pad
        )
        valid = (~video_is_pad).to(dtype=video_loss_token.dtype)
        valid_sum = valid.sum(dim=1).clamp(min=1.0)
        return (video_loss_token * valid).sum(dim=1) / valid_sum

    def training_loss(self, sample, tiled: bool = False):
        inputs = self.build_inputs(sample, tiled=tiled)
        batch_size = inputs["input_latents"].shape[0]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        action = inputs["action"]
        delta_action = inputs["delta_action"]
        action_is_pad = inputs["action_is_pad"]
        image_is_pad = inputs["image_is_pad"]

        if delta_action is None:
            raise ValueError("Internal error: `delta_action` missing from build_inputs.")

        input_latents = inputs["input_latents"]
        noise_video = torch.randn_like(input_latents)
        timestep_video = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size, device=self.device, dtype=input_latents.dtype
        )
        latents = self.train_video_scheduler.add_noise(input_latents, noise_video, timestep_video)
        target_video = self.train_video_scheduler.training_target(input_latents, noise_video, timestep_video)
        if inputs["first_frame_latents"] is not None:
            latents[:, :, 0:1] = inputs["first_frame_latents"]

        # Absolute and delta action each get independent flow-matching noise.
        def _noisy_action_pair(clean_action: torch.Tensor):
            noise = torch.randn_like(clean_action)
            t = self.train_action_scheduler.sample_training_t(
                batch_size=batch_size, device=self.device, dtype=clean_action.dtype
            )
            noisy = self.train_action_scheduler.add_noise(clean_action, noise, t)
            target = self.train_action_scheduler.training_target(clean_action, noise, t)
            return noisy, target, t

        noisy_action_abs, target_action_abs, timestep_action = _noisy_action_pair(action)
        noisy_action_delta, target_action_delta, _ = _noisy_action_pair(delta_action)

        video_pre = self.video_expert.pre_dit(
            x=latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=action,
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
        )
        video_tokens = video_pre["tokens"]
        tokens_per_frame = int(video_pre["meta"]["tokens_per_frame"])
        first_frame_token_len = min(tokens_per_frame, video_tokens.shape[1])

        action_pres: dict[str, dict] = {}
        action_tokens: dict[str, torch.Tensor] = {}
        action_noisy = {
            "action_abs": noisy_action_abs,
            "action_query": noisy_action_abs,
            "action_global": noisy_action_abs,
            "action_delta": noisy_action_delta,
        }
        for name in ACTION_EXPERT_NAMES:
            pre = self.action_experts[name].pre_dit(
                action_tokens=action_noisy[name],
                timestep=timestep_action,
                context=context,
                context_mask=context_mask,
            )
            action_pres[name] = pre
            action_tokens[name] = pre["tokens"] + self.action_type_embeds[name].to(
                dtype=pre["tokens"].dtype, device=pre["tokens"].device
            )

        vggt_images = sample["vggt_image_is_pad"]
        spatial_curr_target = self._encode_vggt_spatial(vggt_images[:, 0:1].to(video_tokens.dtype))
        spatial_future_target = self._encode_vggt_spatial(vggt_images[:, -1:].contiguous().to(video_tokens.dtype))

        noise_sf = torch.randn_like(spatial_future_target)
        timestep_spatial = self.train_spatial_scheduler.sample_training_t(
            batch_size=batch_size, device=self.device, dtype=spatial_future_target.dtype
        )
        noisy_spatial_future = self.train_spatial_scheduler.add_noise(
            spatial_future_target, noise_sf, timestep_spatial
        )
        target_spatial_future = self.train_spatial_scheduler.training_target(
            spatial_future_target, noise_sf, timestep_spatial
        )

        vision_query_init = self._build_vision_query_from_video(
            video_tokens.detach(), first_frame_token_len
        )
        spatial_tokens = torch.cat(
            [vision_query_init, spatial_curr_target, noisy_spatial_future], dim=1
        )
        spatial_pre = self.spatial_expert.pre_dit(spatial_tokens)

        vq_len = vision_query_init.shape[1]
        sc_len = spatial_curr_target.shape[1]
        sf_len = noisy_spatial_future.shape[1]

        attention_mask = self.build_attention_mask(
            video_seq_len=video_tokens.shape[1],
            vision_query_seq_len=vq_len,
            spatial_curr_seq_len=sc_len,
            spatial_future_seq_len=sf_len,
            action_seq_len=action_tokens["action_abs"].shape[1],
            video_tokens_per_frame=tokens_per_frame,
            device=video_tokens.device,
        )

        tokens_out = self.mot(
            embeds_all={"video": video_tokens, "spatial": spatial_tokens, **action_tokens},
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "spatial": spatial_pre["freqs"],
                **{n: action_pres[n]["freqs"] for n in ACTION_EXPERT_NAMES},
            },
            context_all={
                "video": {"context": video_pre["context"], "mask": video_pre["context_mask"]},
                **{n: {"context": action_pres[n]["context"], "mask": action_pres[n]["context_mask"]} for n in ACTION_EXPERT_NAMES},
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "spatial": spatial_pre["t_mod"],
                **{n: action_pres[n]["t_mod"] for n in ACTION_EXPERT_NAMES},
            },
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        spatial_out = tokens_out["spatial"]
        pred_vq = spatial_out[:, :vq_len]
        pred_sc = spatial_out[:, vq_len:vq_len + sc_len]
        pred_sf = spatial_out[:, vq_len + sc_len:]

        pred_actions = {
            n: self.action_experts[n].post_dit(tokens_out[n], action_pres[n]) for n in ACTION_EXPERT_NAMES
        }

        include_initial = inputs["first_frame_latents"] is None
        if inputs["first_frame_latents"] is not None:
            pred_video = pred_video[:, :, 1:]
            target_video = target_video[:, :, 1:]

        loss_video = (
            self._compute_video_loss_per_sample(pred_video, target_video, image_is_pad, include_initial)
            * self.train_video_scheduler.training_weight(timestep_video).to(pred_video.dtype)
        ).mean()

        loss_spatial_curr = self._cosine_alignment_loss(pred_sc, spatial_curr_target)
        loss_spatial_future = (
            F.mse_loss(pred_sf.float(), target_spatial_future.float())
            + 0.5 * self._cosine_alignment_loss(pred_sf, spatial_future_target.detach())
        )
        loss_vision_query = self._cosine_alignment_loss(pred_vq, vision_query_init.detach())

        action_targets = {
            "action_abs": target_action_abs,
            "action_query": target_action_abs,
            "action_global": target_action_abs,
            "action_delta": target_action_delta,
        }
        action_weight = self.train_action_scheduler.training_weight(timestep_action).to(
            device=action.device, dtype=action.dtype
        )
        action_losses = {
            n: self._compute_action_loss(pred_actions[n], action_targets[n], action_is_pad)
            for n in ACTION_EXPERT_NAMES
        }
        loss_action = sum((action_losses[n] * action_weight).mean() for n in ACTION_EXPERT_NAMES)
        loss_action_diversity = self._compute_action_diversity_loss(pred_actions)

        loss_total = (
            self.loss_lambda_video * loss_video
            + self.loss_lambda_action * loss_action
            + self.loss_lambda_spatial * loss_spatial_curr
            + self.loss_lambda_spatial_future * loss_spatial_future
            + self.loss_lambda_vision_query * loss_vision_query
            + self.loss_lambda_action_diversity * loss_action_diversity
        )

        loss_dict = {
            "loss_video": float((self.loss_lambda_video * loss_video).detach().item()),
            "loss_action": float((self.loss_lambda_action * loss_action).detach().item()),
            "loss_action_abs": float(action_losses["action_abs"].mean().detach().item()),
            "loss_action_query": float(action_losses["action_query"].mean().detach().item()),
            "loss_action_global": float(action_losses["action_global"].mean().detach().item()),
            "loss_action_delta": float(action_losses["action_delta"].mean().detach().item()),
            "loss_spatial_curr": float((self.loss_lambda_spatial * loss_spatial_curr).detach().item()),
            "loss_spatial_future": float((self.loss_lambda_spatial_future * loss_spatial_future).detach().item()),
            "loss_vision_query": float((self.loss_lambda_vision_query * loss_vision_query).detach().item()),
            "loss_action_diversity": float((self.loss_lambda_action_diversity * loss_action_diversity).detach().item()),
        }
        return loss_total, loss_dict

    def save_checkpoint(self, path, optimizer=None, step=None):
        payload = {
            "mot": self.mot.state_dict(),
            "spatial_perceiver": self.spatial_perceiver.state_dict(),
            "vision_query_perceiver": self.vision_query_perceiver.state_dict(),
            "video_query_proj": self.video_query_proj.state_dict(),
            "action_type_embeds": {k: v.detach().cpu() for k, v in self.action_type_embeds.items()},
            "step": step,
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
        for key, module in [
            ("spatial_perceiver", self.spatial_perceiver),
            ("vision_query_perceiver", self.vision_query_perceiver),
            ("video_query_proj", self.video_query_proj),
        ]:
            if key in payload:
                module.load_state_dict(payload[key], strict=True)
        if "action_type_embeds" in payload:
            for k, v in payload["action_type_embeds"].items():
                if k in self.action_type_embeds:
                    self.action_type_embeds[k].data.copy_(v.to(self.action_type_embeds[k].device))
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload

    def forward(self, *args, **kwargs):
        return self.training_loss(*args, **kwargs)
