"""
FastWAM MoT variant – spatial future prediction (no vision_query, no depth).

Streams:
  video          : full video latent tokens (causal self-attn)
  spatial_curr   : first-frame VGGT via perceiver (clean), self-attn only
  spatial_future : last-frame VGGT via perceiver + flow noise; attends self + video + spatial_curr
  action         : absolute action; attends self + first-frame video + spatial_curr (NOT future)

All three conditioned streams (video / spatial / action) receive language `context` via cross-attention.
Spatial uses the same text (+ optional proprio) context as video/action, not action-chunk conditioning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from fastwam.utils.logging_config import get_logger

from .action_dit import ActionDiT
from .helpers.loader import load_wan22_ti2v_5b_components
from .yrc_mot import MoT
from .schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from .yrc_spatial_dit import SpatialDiT
from vggt_omega.models import VGGTOmega as VGGT
from .yrc_spatial_perceiver import SpatialPerceiverResampler

logger = get_logger(__name__)


@dataclass(frozen=True)
class MoTSequenceLayout:
    video: slice
    spatial: slice
    spatial_curr: slice
    spatial_future: slice
    action: slice

    @property
    def total_len(self) -> int:
        return self.action.stop


def _slice_range(start: int, length: int) -> tuple[int, slice]:
    end = start + length
    return end, slice(start, end)


class FastWAMFuture(torch.nn.Module):
    def __init__(
        self,
        video_expert,
        action_expert: ActionDiT,
        spatial_expert: SpatialDiT,
        vggt: VGGT,
        spatial_perceiver: SpatialPerceiverResampler,
        mot: MoT,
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
        spatial_infer_shift: float = 5.0,
        spatial_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        loss_lambda_spatial: float = 1.0,
        loss_lambda_spatial_future: float = 1.0,
    ):
        super().__init__()
        self.video_expert = video_expert
        self.action_expert = action_expert
        self.spatial_expert = spatial_expert
        self.vggt = vggt
        self.spatial_perceiver = spatial_perceiver
        self.mot = mot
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
        self.infer_spatial_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=spatial_num_train_timesteps, shift=spatial_infer_shift
        )
        self.train_scheduler = self.train_video_scheduler
        self.infer_scheduler = self.infer_video_scheduler

        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.loss_lambda_video = float(loss_lambda_video)
        self.loss_lambda_action = float(loss_lambda_action)
        self.loss_lambda_spatial = float(loss_lambda_spatial)
        self.loss_lambda_spatial_future = float(loss_lambda_spatial_future)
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
        if action_dit_config is None:
            raise ValueError("`action_dit_config` is required.")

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
        action_expert = ActionDiT.from_pretrained(
            action_dit_config=action_dit_config,
            action_dit_pretrained_path=kwargs.get("action_dit_pretrained_path"),
            skip_dit_load_from_pretrain=kwargs.get("skip_dit_load_from_pretrain", False),
            device=device,
            torch_dtype=torch_dtype,
        )
        spatial_expert = SpatialDiT(
            hidden_dim=spatial_dit_config["hidden_dim"],
            ffn_dim=spatial_dit_config["ffn_dim"],
            eps=spatial_dit_config["eps"],
            num_heads=spatial_dit_config["num_heads"],
            attn_head_dim=spatial_dit_config["attn_head_dim"],
            num_layers=spatial_dit_config["num_layers"],
            text_dim=int(video_dit_config["text_dim"]),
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
        ).to(device=device, dtype=torch_dtype)

        spatial_perceiver_pretrained_path = kwargs.get("spatial_perceiver_pretrained_path")
        if spatial_perceiver_pretrained_path:
            payload = torch.load(spatial_perceiver_pretrained_path, map_location="cpu")
            if isinstance(payload, dict) and "spatial_perceiver" in payload:
                state = payload["spatial_perceiver"]
            elif isinstance(payload, dict) and "perceiver_vae" in payload:
                # Full VAE ckpt: strip `encoder.` prefix
                state = {
                    k[len("encoder.") :]: v
                    for k, v in payload["perceiver_vae"].items()
                    if k.startswith("encoder.")
                }
            elif isinstance(payload, dict) and any(k.startswith("latents") or k.startswith("layers") for k in payload):
                state = payload
            else:
                raise ValueError(
                    f"Unrecognized spatial_perceiver checkpoint format at {spatial_perceiver_pretrained_path}"
                )
            spatial_perceiver.load_state_dict(state, strict=True)
            spatial_perceiver.to(device=device, dtype=torch_dtype)
            logger.info("Loaded spatial_perceiver pretrained weights from %s", spatial_perceiver_pretrained_path)

        if int(action_expert.num_heads) != int(video_expert.num_heads):
            raise ValueError("ActionDiT `num_heads` must match video expert for MoT mixed attention.")
        if int(action_expert.attn_head_dim) != int(video_expert.attn_head_dim):
            raise ValueError("ActionDiT `attn_head_dim` must match video expert for MoT mixed attention.")
        if int(len(action_expert.blocks)) != int(len(video_expert.blocks)):
            raise ValueError("ActionDiT `num_layers` must match video expert.")

        mot = MoT(
            mixtures={
                "video": video_expert,
                "spatial": spatial_expert,
                "action": action_expert,
            },
            mot_checkpoint_mixed_attn=kwargs.get("mot_checkpoint_mixed_attn", True),
        )

        model = cls(
            video_expert=video_expert,
            action_expert=action_expert,
            spatial_expert=spatial_expert,
            vggt=vggt,
            spatial_perceiver=spatial_perceiver,
            mot=mot,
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
            spatial_infer_shift=kwargs.get("spatial_infer_shift", 5.0),
            spatial_num_train_timesteps=kwargs.get("spatial_num_train_timesteps", 1000),
            loss_lambda_video=kwargs.get("loss_lambda_video", 1.0),
            loss_lambda_action=kwargs.get("loss_lambda_action", 1.0),
            loss_lambda_spatial=kwargs.get("loss_lambda_spatial", 1.0),
            loss_lambda_spatial_future=kwargs.get("loss_lambda_spatial_future", 1.0),
        )
        model.model_paths = {
            "video_dit": components.dit_path,
            "vae": components.vae_path,
            "text_encoder": components.text_encoder_path,
            "tokenizer": components.tokenizer_path,
            "action_dit_backbone": kwargs.get("action_dit_pretrained_path"),
        }
        return model

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        self.mot.to(*args, **kwargs)
        if self.text_encoder is not None:
            self.text_encoder.to(*args, **kwargs)
        self.vae.to(*args, **kwargs)
        return self

    @staticmethod
    def _compute_sequence_layout(
        video_seq_len: int,
        spatial_curr_seq_len: int,
        spatial_future_seq_len: int,
        action_seq_len: int,
    ) -> MoTSequenceLayout:
        offset = 0
        offset, video = _slice_range(offset, video_seq_len)
        spatial_len = spatial_curr_seq_len + spatial_future_seq_len
        spatial_start = offset
        offset, spatial = _slice_range(offset, spatial_len)
        offset, action = _slice_range(offset, action_seq_len)
        sc0 = spatial_start
        sf0 = spatial_start + spatial_curr_seq_len
        return MoTSequenceLayout(
            video=video,
            spatial=spatial,
            spatial_curr=slice(sc0, sf0),
            spatial_future=slice(sf0, spatial.stop),
            action=action,
        )

    @torch.no_grad()
    def build_attention_mask(
        self,
        video_seq_len: int,
        spatial_curr_seq_len: int,
        spatial_future_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
    ) -> torch.Tensor:
        layout = self._compute_sequence_layout(
            video_seq_len, spatial_curr_seq_len, spatial_future_seq_len, action_seq_len
        )
        mask = torch.zeros((layout.total_len, layout.total_len), dtype=torch.bool, device=device)

        mask[layout.video, layout.video] = self.video_expert.build_video_to_video_mask(
            video_seq_len=video_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
        )

        first_frame_tokens = min(video_tokens_per_frame, video_seq_len)
        first_video = slice(layout.video.start, layout.video.start + first_frame_tokens)

        # spatial_curr: self only
        mask[layout.spatial_curr, layout.spatial_curr] = True

        # spatial_future: self + full video + spatial_curr
        mask[layout.spatial_future, layout.spatial_future] = True
        mask[layout.spatial_future, layout.video] = True
        mask[layout.spatial_future, layout.spatial_curr] = True

        # action: self + first-frame video + spatial_curr (NOT future)
        mask[layout.action, layout.action] = True
        mask[layout.action, first_video] = True
        mask[layout.action, layout.spatial_curr] = True

        return mask

    @staticmethod
    def _spatial_context_payload(spatial_pre: dict) -> Optional[dict]:
        if "context" not in spatial_pre or "context_mask" not in spatial_pre:
            return None
        return {"context": spatial_pre["context"], "mask": spatial_pre["context_mask"]}

    def _encode_vggt_spatial(
        self,
        vggt_images: torch.Tensor,
        return_attn: bool = False,
    ):
        aggregated_tokens_list, ps_idx = self.vggt.aggregator(vggt_images)
        # VGGT aggregator often runs in float32. Perceiver also casts inputs to
        # self.latents.dtype, so perceiver must live in torch_dtype (see
        # from_pretrained / load_checkpoint). Still cast the output so spatial
        # tokens always match spatial_expert weights (bf16).
        spatial_raw = aggregated_tokens_list[-1][:, 0, ps_idx:, :]
        if return_attn:
            latents, l2p = self.spatial_perceiver(spatial_raw, return_attn=True)
            return latents.to(dtype=self.torch_dtype), l2p, int(spatial_raw.shape[1])
        return self.spatial_perceiver(spatial_raw).to(dtype=self.torch_dtype)

    @staticmethod
    def _cosine_alignment_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_n = F.normalize(pred.float(), dim=-1)
        target_n = F.normalize(target.float(), dim=-1)
        return (1.0 - (pred_n * target_n).sum(dim=-1)).mean()

    @staticmethod
    def _check_resize_height_width(height, width, num_frames):
        if height % 16 != 0:
            height = (height + 15) // 16 * 16
        if width % 16 != 0:
            width = (width + 15) // 16 * 16
        if num_frames % 4 != 1:
            num_frames = (num_frames + 3) // 4 * 4 + 1
        return height, width, num_frames

    @torch.no_grad()
    def encode_prompt(self, prompt: Union[str, Sequence[str]]):
        if self.text_encoder is None or self.tokenizer is None:
            raise ValueError(
                "Prompt encoding requires loaded text encoder/tokenizer. "
                "Set `load_text_encoder=true` or provide precomputed `context/context_mask`."
            )
        ids, mask = self.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device, dtype=torch.bool)
        prompt_emb = self.text_encoder(ids, mask)
        seq_lens = mask.gt(0).sum(dim=1).long()
        for i, v in enumerate(seq_lens):
            prompt_emb[i, v:] = 0
        mask = torch.ones_like(mask)
        return prompt_emb.to(device=self.device), mask

    def _append_proprio_to_context(self, context, context_mask, proprio):
        if self.proprio_encoder is None or proprio is None:
            return context, context_mask
        if proprio.ndim != 2:
            raise ValueError(f"`proprio` must be 2D [B, D], got shape {tuple(proprio.shape)}")
        proprio_token = self.proprio_encoder(
            proprio.to(device=self.device, dtype=context.dtype).unsqueeze(1)
        ).to(dtype=context.dtype)
        proprio_mask = torch.ones((context_mask.shape[0], 1), dtype=torch.bool, device=context_mask.device)
        return torch.cat([context, proprio_token], dim=1), torch.cat([context_mask, proprio_mask], dim=1)

    @torch.no_grad()
    def _encode_video_latents(self, video_tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        return self.vae.encode(
            video_tensor,
            device=self.device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )

    @torch.no_grad()
    def _encode_input_image_latents_tensor(
        self, input_image: torch.Tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)
    ):
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        image = input_image.to(device=self.device)[0].unsqueeze(1)
        z = self.vae.encode(
            [image], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride
        )
        if isinstance(z, list):
            z = z[0].unsqueeze(0)
        return z

    def _decode_latents(self, latents, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        video_tensor = self.vae.decode(
            latents, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride
        )
        video_tensor = video_tensor.squeeze(0).detach().float().clamp(-1, 1)
        video_tensor = ((video_tensor + 1.0) * 127.5).to(torch.uint8).cpu()
        frames = []
        for t in range(video_tensor.shape[1]):
            frame = video_tensor[:, t].permute(1, 2, 0).numpy()
            frames.append(Image.fromarray(frame))
        return frames

    def build_inputs(self, sample, tiled: bool = False):
        video = sample["video"]
        if "context" not in sample or "context_mask" not in sample:
            raise ValueError(
                "FastWAM training requires `sample['context']` and `sample['context_mask']`."
            )
        context = sample["context"]
        context_mask = sample["context_mask"]
        proprio = sample.get("proprio", None)
        if video.ndim != 5:
            raise ValueError(f"`sample['video']` must be 5D [B, 3, T, H, W], got shape {tuple(video.shape)}")
        if video.shape[1] != 3:
            raise ValueError(f"`sample['video']` channel dimension must be 3, got shape {tuple(video.shape)}")

        batch_size, _, num_frames, height, width = video.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(f"Video spatial dims must be multiples of 16, got H={height}, W={width}")
        if num_frames % 4 != 1:
            raise ValueError(f"Video T must satisfy T % 4 == 1, got T={num_frames}")
        if num_frames <= 1:
            raise ValueError(f"Video T must be > 1 for future-spatial training, got T={num_frames}")

        if "action" not in sample:
            raise ValueError("`sample['action']` is required for FastWAM training.")
        action = sample["action"]
        if action.ndim != 3:
            raise ValueError(f"`sample['action']` must be 3D [B, T, a_dim], got shape {tuple(action.shape)}")
        action_horizon = int(action.shape[1])
        if action_horizon % (num_frames - 1) != 0:
            raise ValueError(
                f"`sample['action']` temporal dimension must be divisible by video transitions "
                f"({num_frames - 1}), got {action_horizon}"
            )

        action_is_pad = sample.get("action_is_pad", None)
        if action_is_pad is not None:
            if action_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['action_is_pad']` must be 2D [B, T], got shape {tuple(action_is_pad.shape)}"
                )
            if action_is_pad.shape[0] != batch_size or action_is_pad.shape[1] != action_horizon:
                raise ValueError(
                    "`sample['action_is_pad']` shape mismatch: "
                    f"got {tuple(action_is_pad.shape)} vs expected ({batch_size}, {action_horizon})"
                )

        image_is_pad = sample.get("image_is_pad", None)
        if image_is_pad is not None:
            if image_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['image_is_pad']` must be 2D [B, T], got shape {tuple(image_is_pad.shape)}"
                )
            if image_is_pad.shape[0] != batch_size or image_is_pad.shape[1] != num_frames:
                raise ValueError(
                    "`sample['image_is_pad']` shape mismatch: "
                    f"got {tuple(image_is_pad.shape)} vs expected ({batch_size}, {num_frames})"
                )

        input_video = video.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        input_latents = self._encode_video_latents(input_video, tiled=tiled)

        first_frame_latents = None
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))
        if fuse_flag:
            first_frame_latents = input_latents[:, :, 0:1]

        if context.ndim != 3 or context_mask.ndim != 2:
            raise ValueError(
                f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
            )
        context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if self.proprio_encoder is not None:
            if proprio is None:
                raise ValueError("`sample['proprio']` is required when `proprio_dim` is enabled.")
            if proprio.ndim != 3:
                raise ValueError(f"`sample['proprio']` must be 3D [B, T, d], got shape {tuple(proprio.shape)}")
            if proprio.shape[2] != self.proprio_dim:
                raise ValueError(
                    f"`sample['proprio']` last dim must be {self.proprio_dim}, got {proprio.shape[2]}"
                )
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio[:, 0, :].to(device=self.device, dtype=self.torch_dtype),
            )

        action = action.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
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
            "action_is_pad": action_is_pad,
            "image_is_pad": image_is_pad,
        }

    def _compute_video_loss_per_sample(
        self,
        pred_video: torch.Tensor,
        target_video: torch.Tensor,
        image_is_pad: Optional[torch.Tensor],
        include_initial_video_step: bool,
    ) -> torch.Tensor:
        video_loss_token = F.mse_loss(pred_video.float(), target_video.float(), reduction="none").mean(
            dim=(1, 3, 4)
        )
        if image_is_pad is None:
            return video_loss_token.mean(dim=1)

        temporal_factor = int(self.vae.temporal_downsample_factor)
        if temporal_factor <= 0:
            raise ValueError(f"`vae.temporal_downsample_factor` must be positive, got {temporal_factor}.")
        if image_is_pad.shape[1] < 1:
            raise ValueError("`image_is_pad` must contain at least one frame.")
        if (image_is_pad.shape[1] - 1) % temporal_factor != 0:
            raise ValueError(
                "Cannot align `image_is_pad` with video latent steps: "
                f"num_frames={image_is_pad.shape[1]}, temporal_downsample_factor={temporal_factor}."
            )

        tail_is_pad = image_is_pad[:, 1:]
        latent_tail_is_pad = tail_is_pad.view(image_is_pad.shape[0], -1, temporal_factor).all(dim=2)
        if include_initial_video_step:
            video_is_pad = torch.cat([image_is_pad[:, :1], latent_tail_is_pad], dim=1)
        else:
            video_is_pad = latent_tail_is_pad

        if video_is_pad.shape[1] != video_loss_token.shape[1]:
            raise ValueError(
                "Video-loss mask shape mismatch: "
                f"mask steps={video_is_pad.shape[1]}, loss steps={video_loss_token.shape[1]}."
            )

        valid = (~video_is_pad).to(device=video_loss_token.device, dtype=video_loss_token.dtype)
        valid_sum = valid.sum(dim=1).clamp(min=1.0)
        return (video_loss_token * valid).sum(dim=1) / valid_sum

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

        noise_sf = torch.randn_like(spatial_future_gt)
        timestep_spatial = self.train_spatial_scheduler.sample_training_t(
            batch_size=batch_size, device=self.device, dtype=spatial_future_gt.dtype
        )
        noisy_spatial_future = self.train_spatial_scheduler.add_noise(
            spatial_future_gt, noise_sf, timestep_spatial
        )
        target_spatial_future = self.train_spatial_scheduler.training_target(
            spatial_future_gt, noise_sf, timestep_spatial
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
        loss_spatial_future = (
            F.mse_loss(pred_sf.float(), target_spatial_future.float())
            + 0.5 * self._cosine_alignment_loss(pred_sf, spatial_future_gt.detach())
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
        )
        loss_dict = {
            "loss_video": float((self.loss_lambda_video * loss_video).detach().item()),
            "loss_action": float((self.loss_lambda_action * loss_action).detach().item()),
            "loss_spatial_curr": float((self.loss_lambda_spatial * loss_spatial_curr).detach().item()),
            "loss_spatial_future": float(
                (self.loss_lambda_spatial_future * loss_spatial_future).detach().item()
            ),
        }
        return loss_total, loss_dict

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
        # SpatialDiT has no per-token timestep; future FM timestep is applied via noisy tokens.
        _ = timestep_spatial
        spatial_pre = self.spatial_expert.pre_dit(
            spatial_tokens,
            context=context,
            context_mask=context_mask,
        )

        sc_len = spatial_curr.shape[1]
        sf_len = latents_spatial_future.shape[1]
        attention_mask = self.build_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            spatial_curr_seq_len=sc_len,
            spatial_future_seq_len=sf_len,
            action_seq_len=action_pre["tokens"].shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )

        tokens_out = self.mot(
            embeds_all={
                "video": video_pre["tokens"],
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

    @torch.no_grad()
    def infer_joint(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_video_frames: int,
        action_horizon: int,
        action: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        vggt_image_is_pad: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        del negative_prompt, text_cfg_scale
        self.eval()
        if vggt_image_is_pad is None:
            raise ValueError("`vggt_image_is_pad` is required for FastWAMFuture infer.")

        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        checked_h, checked_w, checked_t = self._check_resize_height_width(height, width, num_video_frames)
        if (checked_h, checked_w) != (height, width):
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if checked_t != num_video_frames:
            raise ValueError(f"`num_video_frames` must satisfy T % 4 == 1, got {num_video_frames}")

        if action is not None:
            if action.ndim == 2:
                action = action.unsqueeze(0)
            if action.ndim != 3 or action.shape[0] != 1 or action.shape[1] != action_horizon:
                raise ValueError(
                    f"`action` must have shape [1, T, a_dim] or [T, a_dim], got {tuple(action.shape)} "
                    f"with action_horizon={action_horizon}"
                )
            action = action.to(device=self.device, dtype=self.torch_dtype)

        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None`.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif not (proprio.ndim == 2 and proprio.shape[0] == 1):
                raise ValueError(f"`proprio` must be [D] or [1,D], got shape {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        if vggt_image_is_pad.ndim == 4:
            vggt_image_is_pad = vggt_image_is_pad.unsqueeze(0)
        vggt_image_is_pad = vggt_image_is_pad.to(device=self.device, dtype=self.torch_dtype)
        spatial_curr = self._encode_vggt_spatial(vggt_image_is_pad[:, 0:1].contiguous())

        latent_t = (num_video_frames - 1) // self.vae.temporal_downsample_factor + 1
        latent_h = height // self.vae.upsampling_factor
        latent_w = width // self.vae.upsampling_factor

        video_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        action_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        spatial_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)

        latents_video = torch.randn(
            (1, self.vae.model.z_dim, latent_t, latent_h, latent_w),
            generator=video_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=action_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        latents_spatial_future = torch.randn(
            spatial_curr.shape,
            generator=spatial_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(input_image=input_image, tiled=tiled)
        latents_video[:, :, 0:1] = first_frame_latents.clone()
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")
        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(context, context_mask, proprio)

        infer_timesteps_video, infer_deltas_video = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_video.dtype,
            shift_override=sigma_shift,
        )
        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        infer_timesteps_spatial, infer_deltas_spatial = self.infer_spatial_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_spatial_future.dtype,
            shift_override=sigma_shift,
        )

        for (
            step_t_video,
            step_delta_video,
            step_t_action,
            step_delta_action,
            step_t_spatial,
            step_delta_spatial,
        ) in zip(
            infer_timesteps_video,
            infer_deltas_video,
            infer_timesteps_action,
            infer_deltas_action,
            infer_timesteps_spatial,
            infer_deltas_spatial,
        ):
            timestep_video = step_t_video.unsqueeze(0).to(dtype=latents_video.dtype, device=self.device)
            timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)
            timestep_spatial = step_t_spatial.unsqueeze(0).to(
                dtype=latents_spatial_future.dtype, device=self.device
            )
            pred_video, pred_action, pred_sf = self._predict_joint_noise(
                latents_video=latents_video,
                latents_action=latents_action,
                latents_spatial_future=latents_spatial_future,
                spatial_curr=spatial_curr,
                timestep_video=timestep_video,
                timestep_action=timestep_action,
                timestep_spatial=timestep_spatial,
                context=context,
                context_mask=context_mask,
                fuse_vae_embedding_in_latents=fuse_flag,
                gt_action=action,
            )
            latents_video = self.infer_video_scheduler.step(pred_video, step_delta_video, latents_video)
            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)
            latents_spatial_future = self.infer_spatial_scheduler.step(
                pred_sf, step_delta_spatial, latents_spatial_future
            )
            latents_video[:, :, 0:1] = first_frame_latents.clone()

        return {
            "video": self._decode_latents(latents_video, tiled=tiled),
            "action": latents_action[0].detach().to(device="cpu", dtype=torch.float32),
            "spatial_future": latents_spatial_future[0].detach().to(device="cpu", dtype=torch.float32),
        }

    @torch.no_grad()
    def infer_action(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        vggt_image_is_pad: Optional[torch.Tensor] = None,
        deformable_attn_image: Optional[Any] = None,
        deformable_attn_image_source: Optional[str] = None,
        # ---- optional attention visualization (also via FASTWAM_ATTN_VIS_DIR) ----
        vis_dir: Optional[str] = None,
        vis_steps: Optional[list] = None,
        vis_layers: Optional[list] = None,
        vis_tag: str = "",
        enable_attn_vis: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Action-only infer: action never attends future spatial, so SF is omitted."""
        from .yrc_mot_attn_vis import resolve_attn_vis_config, save_action_attention_visualizations
        from .yrc_attention_projection_v2 import save_attention_projection_v2
        import os
        import json
        from pathlib import Path

        del negative_prompt, text_cfg_scale
        self.eval()
        deformable_vis_dir = os.environ.get("FASTWAM_DEFORMABLE_ATTN_DIR", "").strip()
        deformable_vis_limit = max(1, int(os.environ.get("FASTWAM_DEFORMABLE_ATTN_MAX_FRAMES", "6")))
        deformable_layers = getattr(getattr(self.mot, "fusion_recommendation", None), "layers", None)
        if deformable_vis_dir and deformable_layers is not None:
            for layer in deformable_layers:
                layer._capture_deformable_attention = True
        qk_stats_dir = os.environ.get("FASTWAM_QK_STATS_DIR", "")
        if os.environ.get("FASTWAM_QK_STATS", "0") == "1":
            self.mot.reset_qk_stats()
            self.mot._qk_denoise_step = -1
        if vggt_image_is_pad is None:
            raise ValueError("`vggt_image_is_pad` is required for FastWAMFuture infer_action.")
        if str(getattr(self.video_expert, "video_attention_mask_mode", "")) != "first_frame_causal":
            raise ValueError("`infer_action` requires `video_attention_mask_mode='first_frame_causal'`.")

        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )

        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None`.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif not (proprio.ndim == 2 and proprio.shape[0] == 1):
                raise ValueError(f"`proprio` must be [D] or [1,D], got shape {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        if vggt_image_is_pad.ndim == 4:
            vggt_image_is_pad = vggt_image_is_pad.unsqueeze(0)
        vggt_image_is_pad = vggt_image_is_pad.to(device=self.device, dtype=self.torch_dtype)

        generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(input_image=input_image, tiled=tiled)
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")
        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(context, context_mask, proprio)

        timestep_video = torch.zeros(
            (first_frame_latents.shape[0],), dtype=first_frame_latents.dtype, device=self.device
        )
        video_pre = self.video_expert.pre_dit(
            x=first_frame_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_flag,
        )
        video_seq_len = int(video_pre["tokens"].shape[1])

        vis_cfg = resolve_attn_vis_config(
            vis_dir=vis_dir,
            vis_steps=vis_steps,
            vis_layers=vis_layers,
            num_inference_steps=num_inference_steps,
            num_layers=self.mot.num_layers,
            enable_attn_vis=enable_attn_vis,
        )
        spatial_latent_to_patch = None
        spatial_raw_n = None
        if vis_cfg is not None:
            spatial_curr, l2p_curr, spatial_raw_n = self._encode_vggt_spatial(
                vggt_image_is_pad[:, 0:1].contiguous(), return_attn=True
            )
        else:
            spatial_curr = self._encode_vggt_spatial(vggt_image_is_pad[:, 0:1].contiguous())
            l2p_curr = None
        # Placeholder future tokens (action mask does not attend them).
        spatial_future = torch.zeros_like(spatial_curr)
        spatial_tokens = torch.cat([spatial_curr, spatial_future], dim=1)
        if l2p_curr is not None:
            # Pad SF rows with zeros so latent→patch aligns with [curr|future] key span.
            pad = torch.zeros(
                (l2p_curr.shape[0], spatial_future.shape[1], l2p_curr.shape[2]),
                device=l2p_curr.device,
                dtype=l2p_curr.dtype,
            )
            spatial_latent_to_patch = torch.cat([l2p_curr, pad], dim=1)
        spatial_pre = self.spatial_expert.pre_dit(
            spatial_tokens,
            context=context,
            context_mask=context_mask,
        )
        sc_len = spatial_curr.shape[1]
        sf_len = spatial_future.shape[1]
        spatial_seq_len = spatial_tokens.shape[1]

        attention_mask = self.build_attention_mask(
            video_seq_len=video_seq_len,
            spatial_curr_seq_len=sc_len,
            spatial_future_seq_len=sf_len,
            action_seq_len=latents_action.shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )

        self.mot.set_vis_cache_meta(video_seq_len=video_seq_len, spatial_seq_len=spatial_seq_len)
        video_spatial_kv_cache = self.mot.prefill_video_spatial_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            video_context_payload={
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
            },
            spatial_tokens=spatial_tokens,
            spatial_freqs=spatial_pre["freqs"],
            spatial_t_mod=spatial_pre["t_mod"],
            spatial_context_payload=self._spatial_context_payload(spatial_pre),
            video_spatial_attention_mask=attention_mask[
                : video_seq_len + spatial_seq_len, : video_seq_len + spatial_seq_len
            ],
        )

        grid = video_pre["meta"]["grid_size"]
        video_grid_hw = (int(grid[1]), int(grid[2]))
        video_tpf = int(video_pre["meta"]["tokens_per_frame"])
        vggt_vis = vggt_image_is_pad
        while vggt_vis.ndim > 3:
            vggt_vis = vggt_vis[0]

        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        for step_idx, (step_t_action, step_delta_action) in enumerate(
            zip(infer_timesteps_action, infer_deltas_action)
        ):
            if os.environ.get("FASTWAM_QK_STATS", "0") == "1":
                self.mot._qk_denoise_step = int(step_idx)
            timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)
            record_this = vis_cfg is not None and step_idx in vis_cfg["vis_steps"]
            if record_this:
                self.mot.enable_record(layers=vis_cfg["vis_layers"])
            else:
                self.mot.disable_record()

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
                video_kv_cache=video_spatial_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len + spatial_seq_len,
            )
            pred_action = self.action_expert.post_dit(action_tokens, action_pre)

            if record_this:
                weights = self.mot.get_and_reset_attention_weights()
                step_dir = os.path.join(vis_cfg["vis_dir"], f"infer_action_{vis_tag}".rstrip("_"))
                for info in weights:
                    if info["layer_idx"] not in vis_cfg["vis_layers"]:
                        continue
                    head_indices = (
                        sorted(vis_cfg["vis_heads"])
                        if vis_cfg["per_head"]
                        else [None]
                    )
                    for head_idx in head_indices:
                        common_vis_kwargs = dict(
                            attn_info=info,
                            save_dir=step_dir,
                            step_idx=step_idx,
                            layer_idx=int(info["layer_idx"]),
                            input_image=input_image,
                            vggt_image=vggt_vis,
                            video_grid_hw=video_grid_hw,
                            video_tokens_per_frame=video_tpf,
                            tag=vis_tag,
                            head_idx=head_idx,
                        )
                        if vis_cfg["projection"] == "legacy":
                            save_action_attention_visualizations(
                                **common_vis_kwargs,
                                spatial_latent_to_patch_attn=spatial_latent_to_patch,
                                spatial_raw_tokens=spatial_raw_n,
                                skip_image=vis_cfg["skip_image"],
                            )
                        else:
                            save_attention_projection_v2(
                                **common_vis_kwargs,
                                spatial_latent_to_patch_attn=spatial_latent_to_patch,
                                spatial_patch_size=int(self.vggt.aggregator.patch_size),
                                skip_image=vis_cfg["skip_image"],
                            )
                self.mot.disable_record()

            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)

        self.mot.disable_record()
        if qk_stats_dir:
            self.mot.dump_qk_stats(qk_stats_dir)
        if deformable_vis_dir and deformable_layers is not None:
            frame_idx = int(getattr(self, "_deformable_attn_frame_idx", 0))
            if frame_idx < deformable_vis_limit:
                from .yrc_attention_projection_v2 import _to_uint8_image
                from PIL import Image

                out_dir = Path(deformable_vis_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                if deformable_attn_image is not None:
                    # This is the raw head_camera observation supplied by the
                    # policy; do not try to infer camera boundaries in mosaic.
                    rgb = _to_uint8_image(deformable_attn_image)
                    head_image_source = deformable_attn_image_source or "explicit_deformable_attn_image"
                else:
                    # Safe fallback for ad-hoc callers that only provide the
                    # model's head+wrists mosaic (head occupies rows 0:256).
                    mosaic = _to_uint8_image(input_image)
                    head_height = max(1, (mosaic.shape[0] * 2) // 3)
                    rgb = mosaic[:head_height]
                    head_image_source = "top_two_thirds_mosaic_fallback"
                Image.fromarray(rgb).save(out_dir / f"frame_{frame_idx:04d}.jpg", quality=92)
                layer_payload = {}
                for layer_idx, layer in enumerate(deformable_layers):
                    payload = getattr(layer, "_last_deformable_attention", None)
                    if payload is None:
                        continue
                    layer_payload[str(layer_idx)] = {
                        name: value.numpy().tolist() for name, value in payload.items()
                    }
                metadata = {
                    "frame": frame_idx,
                    "denoising_step": int(num_inference_steps) - 1,
                    "num_inference_steps": int(num_inference_steps),
                    "image": f"frame_{frame_idx:04d}.jpg",
                    "head_image_hw": [int(rgb.shape[0]), int(rgb.shape[1])],
                    "head_image_source": head_image_source,
                    "layers": layer_payload,
                }
                (out_dir / f"frame_{frame_idx:04d}.json").write_text(
                    json.dumps(metadata, separators=(",", ":")), encoding="utf-8"
                )
                self._deformable_attn_frame_idx = frame_idx + 1
        return {
            "action": latents_action[0].detach().to(device="cpu", dtype=torch.float32),
        }

    @torch.no_grad()
    def infer(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_frames: int,
        action: Optional[torch.Tensor] = None,
        action_horizon: Optional[int] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 5.0,
        action_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        vggt_image_is_pad: Optional[torch.Tensor] = None,
    ):
        del action_cfg_scale
        return self.infer_joint(
            prompt=prompt,
            input_image=input_image,
            num_video_frames=num_frames,
            action_horizon=action_horizon,
            action=action,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            negative_prompt=negative_prompt,
            text_cfg_scale=text_cfg_scale,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
            tiled=tiled,
            vggt_image_is_pad=vggt_image_is_pad,
        )

    def save_checkpoint(self, path, optimizer=None, step=None):
        payload = {
            "mot": self.mot.state_dict(),
            "spatial_perceiver": self.spatial_perceiver.state_dict(),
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
        else:
            raise ValueError(f"Checkpoint missing `mot` key: {path}")
        if "spatial_perceiver" in payload:
            self.spatial_perceiver.load_state_dict(payload["spatial_perceiver"], strict=True)
            self.spatial_perceiver.to(device=self.device, dtype=self.torch_dtype)
        else:
            logger.warning("Checkpoint has no `spatial_perceiver` weights; keeping current params.")
        if self.proprio_encoder is not None:
            if "proprio_encoder" in payload:
                self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
                self.proprio_encoder.to(device=self.device, dtype=self.torch_dtype)
            else:
                logger.warning("Checkpoint has no `proprio_encoder` weights; keeping current params.")
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload

    def forward(self, *args, **kwargs):
        return self.training_loss(*args, **kwargs)
