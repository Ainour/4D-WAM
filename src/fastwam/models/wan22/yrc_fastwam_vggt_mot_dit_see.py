"""
FastWAM with built-in attention visualization during `infer_joint`.

Usage:
    model = FastWAM_see.from_wan22_pretrained(...)
    out = model.infer_joint(
        prompt="...",
        input_image=input_image,
        num_video_frames=33,
        action_horizon=32,
        vis_dir="./attn_vis/",
        vis_steps=[0, 5, 10, 14],
        vis_layers=[0, 5, 10, 15, 20, 25, 29],
    )
    # Attention maps are saved automatically to ./attn_vis/
"""
from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from fastwam.utils.logging_config import get_logger

from .action_dit import ActionDiT
from .helpers.loader import load_wan22_ti2v_5b_components
from .schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler

from .yrc_spatial_dit import SpatialDiT
from vggt.models.vggt import VGGT
from .yrc_vggt_tools import CrossAttention, EncoderDown, DecoderDown


import os
from typing import Optional

import torch
import torch.nn.functional as F
from fastwam.utils.logging_config import get_logger

from .yrc_fastwam_vggt_mot_dit import FastWAM
from .yrc_mot_see import MoT

logger = get_logger(__name__)


import os
import numpy as np


def _save_attention_fig(
    attn_info: dict,
    save_path: str,
    step_idx: int,
    layer_idx: int,
    vis_cross_only: bool = False,
):
    import matplotlib.pyplot as plt

    attn = (
        attn_info["attn_weights_avg"][0]
        .float()
        .cpu()
        .numpy()
    )  # (S,S)

    seq_lens = attn_info["seq_lens"]
    expert_order = attn_info["expert_order"]

    # -------------------------
    # token boundaries
    # -------------------------
    lv = seq_lens[expert_order.index("video")]
    ls = seq_lens[expert_order.index("spatial")]
    la = seq_lens[expert_order.index("action")]

    v0, v1 = 0, lv
    s0, s1 = v1, v1 + ls
    a0, a1 = s1, s1 + la

    v_slice = slice(v0, v1)
    s_slice = slice(s0, s1)
    a_slice = slice(a0, a1)

    # =========================
    # modality-level routing
    # =========================
    modal = np.zeros((3, 3))

    slices = [
        v_slice,
        s_slice,
        a_slice,
    ]

    for i in range(3):
        for j in range(3):

            sub = attn[
                slices[i],
                slices[j],
            ]

            # mean over queries
            # sum over keys
            mass = sub.sum(axis=-1).mean()

            modal[i, j] = mass

    labels = [
        "Video",
        "Spatial",
        "Action",
    ]

    # =========================
    # figure
    # =========================
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 6),
    )

    # =====================================
    # left: token-level (global scale)
    # =====================================
    ax = axes[0]

    global_min = float(attn.min())
    global_max = float(attn.max())

    im = ax.imshow(
        attn,
        cmap="magma",
        aspect="auto",
        vmin=global_min,
        vmax=global_max,
    )

    for x in [v1, s1]:
        ax.axvline(
            x - 0.5,
            color="cyan",
            linewidth=1,
        )

        ax.axhline(
            x - 0.5,
            color="cyan",
            linewidth=1,
        )

    ax.set_title(
        f"Token Attention\n"
        f"[{global_min:.4f}, {global_max:.4f}]"
    )

    ax.set_xlabel("Key")
    ax.set_ylabel("Query")

    plt.colorbar(
        im,
        ax=ax,
        fraction=0.046,
    )

    # =====================================
    # right: modality-level
    # =====================================
    ax = axes[1]

    im2 = ax.imshow(
        modal,
        cmap="Blues",
        vmin=0,
        vmax=1,
    )

    ax.set_xticks(
        range(3),
        labels,
    )

    ax.set_yticks(
        range(3),
        labels,
    )

    ax.set_xlabel("Key")
    ax.set_ylabel("Query")

    ax.set_title(
        "Modality Routing"
    )

    for i in range(3):
        for j in range(3):

            ax.text(
                j,
                i,
                f"{modal[i,j]:.3f}",
                ha="center",
                va="center",
                fontsize=11,
            )

    plt.colorbar(
        im2,
        ax=ax,
        fraction=0.046,
    )

    fig.suptitle(
        f"Step={step_idx} | Layer={layer_idx}",
        fontsize=14,
    )

    plt.tight_layout()

    os.makedirs(
        os.path.dirname(save_path),
        exist_ok=True,
    )

    plt.savefig(
        save_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()

class FastWAM_see(FastWAM):
    """
    Identical to FastWAM but runs attention visualization automatically
    inside the denoising loop of `infer_joint`.
    """

    @classmethod
    def from_wan22_pretrained(
        cls,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        model_id: str = "Wan-AI/Wan2.2-TI2V-5B",
        tokenizer_model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
        tokenizer_max_len: int = 512,
        load_text_encoder: bool = True,
        proprio_dim: Optional[int] = None,
        redirect_common_files: bool = True,
        video_dit_config: dict[str, Any] | None = None,
        action_dit_config: dict[str, Any] | None = None,
        spatial_dit_config: dict[str, Any] | None = None,
        action_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        mot_checkpoint_mixed_attn: bool = True,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        vggt_pretrained_path: str | None = None,
    ):
        if video_dit_config is None:
            raise ValueError("`video_dit_config` is required for FastWAM.from_wan22_pretrained().")
        if "text_dim" not in video_dit_config:
            raise ValueError("`video_dit_config['text_dim']` is required for FastWAM.")

        components = load_wan22_ti2v_5b_components(
            device=device,
            torch_dtype=torch_dtype,
            model_id=model_id,
            tokenizer_model_id=tokenizer_model_id,
            tokenizer_max_len=tokenizer_max_len,
            redirect_common_files=redirect_common_files,
            dit_config=video_dit_config,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            load_text_encoder=load_text_encoder,
        )

        video_expert = components.dit
        action_expert = ActionDiT.from_pretrained(
            action_dit_config=action_dit_config,
            action_dit_pretrained_path=action_dit_pretrained_path,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            device=device,
            torch_dtype=torch_dtype,
        )

        spatial_expert = SpatialDiT(
            hidden_dim=spatial_dit_config['hidden_dim'],
            ffn_dim=spatial_dit_config['ffn_dim'],
            eps=spatial_dit_config['eps'],
            num_heads=spatial_dit_config['num_heads'],
            attn_head_dim=spatial_dit_config['attn_head_dim'],
            num_layers=spatial_dit_config['num_layers'],
        ).to(device=device, dtype=torch_dtype)
        vggt = VGGT.from_pretrained(vggt_pretrained_path)
        for name, param in vggt.named_parameters():
            param.requires_grad = False
        
        spatial_encoder = EncoderDown()
        spatial_decoder = DecoderDown()
        # hidden_size = 3072
        # spatial_projector = nn.Linear(2048, hidden_size)

        if int(action_expert.num_heads) != int(video_expert.num_heads):
            raise ValueError("ActionDiT `num_heads` must match video expert for MoT mixed attention.")
        if int(action_expert.attn_head_dim) != int(video_expert.attn_head_dim):
            raise ValueError("ActionDiT `attn_head_dim` must match video expert for MoT mixed attention.")
        if int(len(action_expert.blocks)) != int(len(video_expert.blocks)):
            raise ValueError("ActionDiT `num_layers` must match video expert.")

        mot = MoT(
            mixtures={"video": video_expert, "spatial": spatial_expert, "action": action_expert},
            # mixtures={"video": video_expert, "action": action_expert},
            mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        )

        model = cls(
            video_expert=video_expert,
            action_expert=action_expert,
            spatial_expert=spatial_expert,
            spatial_encoder=spatial_encoder,
            spatial_decoder=spatial_decoder, 
            vggt=vggt,
            mot=mot,
            vae=components.vae,
            text_encoder=components.text_encoder,
            tokenizer=components.tokenizer,
            text_dim=int(video_dit_config["text_dim"]),
            proprio_dim=proprio_dim,
            device=device,
            torch_dtype=torch_dtype,
            video_train_shift=video_train_shift,
            video_infer_shift=video_infer_shift,
            video_num_train_timesteps=video_num_train_timesteps,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            loss_lambda_video=loss_lambda_video,
            loss_lambda_action=loss_lambda_action,
        )
        model.model_paths = {
            "video_dit": components.dit_path,
            "vae": components.vae_path,
            "text_encoder": components.text_encoder_path,
            "tokenizer": components.tokenizer_path,
            "action_dit_backbone": (
                "SKIPPED_PRETRAIN" if skip_dit_load_from_pretrain else action_dit_pretrained_path
            ),
        }
        return model

    def infer_joint(
        self,
        prompt=None,
        input_image=None,
        num_video_frames=33,
        action_horizon=32,
        action=None,
        proprio=None,
        context=None,
        context_mask=None,
        negative_prompt=None,
        text_cfg_scale=1.0,
        num_inference_steps=50,
        sigma_shift=1.0,
        seed=None,
        rand_device="cuda",
        tiled=None,
        test_action_with_infer_action=False,
        vggt_image_is_pad=False,
        # ---- visualization params ----
        vis_dir: Optional[str] = "/mnt/data/nas/yangrc/see_attention",
        vis_steps: Optional[list[int]] = None,
        vis_layers: Optional[list[int]] = None,
        vis_cross_only: bool = False,
    ):
        """
        Identical to FastWAM.infer_joint, but saves attention maps to `vis_dir`
        during the denoising loop when vis_dir is set.

        Additional args:
            vis_dir:        Directory to save attention maps. If None, no visualization.
            vis_steps:     Which denoising steps to visualize. Defaults to all steps.
            vis_layers:    Which layers to visualize. Defaults to all layers.
            vis_cross_only: If True, only plots the 3 cross-attention panels (saves space).
        """
        if vis_dir is None:
            # no visualization requested — delegate entirely to parent
            return super().infer_joint(
                prompt=prompt,
                input_image=input_image,
                num_video_frames=num_video_frames,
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
                test_action_with_infer_action=test_action_with_infer_action,
                vggt_image_is_pad=vggt_image_is_pad,
            )

        # =====================================================================
        # All the setup (identical to FastWAM.infer_joint)
        # =====================================================================
        self.eval()
        if test_action_with_infer_action:
            if seed is None:
                raise ValueError("`test_action_with_infer_action=True` requires non-null `seed`.")
            action_only_out = self.infer_action(
                prompt=prompt,
                input_image=input_image.clone(),
                action_horizon=action_horizon,
                context=context.clone() if context is not None else None,
                context_mask=context_mask.clone() if context_mask is not None else None,
                num_inference_steps=num_inference_steps,
                sigma_shift=sigma_shift,
                seed=seed,
                rand_device=rand_device,
                tiled=tiled,
                proprio=proprio.clone() if proprio is not None else None,
            )["action"]

        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must be shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        checked_h, checked_w, checked_t = self._check_resize_height_width(height, width, num_video_frames)
        if (checked_h, checked_w) != (height, width):
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if checked_t != num_video_frames:
            raise ValueError(
                f"`num_video_frames` must satisfy T % 4 == 1, got {num_video_frames}"
            )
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
            elif proprio.ndim == 2 and proprio.shape[0] == 1:
                pass
            else:
                raise ValueError(f"`proprio` must be [D] or [1,D], got shape {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        latent_t = (num_video_frames - 1) // self.vae.temporal_downsample_factor + 1
        latent_h = height // self.vae.upsampling_factor
        latent_w = width // self.vae.upsampling_factor

        video_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        action_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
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
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )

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

        # =====================================================================
        # Denoising loop with on-the-fly attention visualization
        # =====================================================================
        vis_steps_set = set(vis_steps) if vis_steps is not None else None
        total_steps = len(infer_timesteps_video)

        self.mot.enable_record()

        for step_idx, (step_t_video, step_delta_video, step_t_action, step_delta_action) in enumerate(zip(
            infer_timesteps_video,
            infer_deltas_video,
            infer_timesteps_action,
            infer_deltas_action,
        )):
            timestep_video = step_t_video.unsqueeze(0).to(dtype=latents_video.dtype, device=self.device)
            timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)

            pred_video_posi, pred_action_posi = self._predict_joint_noise(
                latents_video=latents_video,
                latents_action=latents_action,
                timestep_video=timestep_video,
                timestep_action=timestep_action,
                context=context,
                context_mask=context_mask,
                fuse_vae_embedding_in_latents=fuse_flag,
                gt_action=action,
                vggt_image_is_pad=vggt_image_is_pad,
            )
            pred_video = pred_video_posi
            pred_action = pred_action_posi

            # ---- visualize if this step is requested ----
            should_vis = (vis_steps_set is None) or (step_idx in vis_steps_set)
            if should_vis:
                step_weights = self.mot.get_and_reset_attention_weights()
                num_layers = len(step_weights)
                layers_to_vis = (
                    vis_layers if vis_layers is not None else list(range(num_layers))
                )
                for layer_idx in layers_to_vis:
                    if layer_idx >= num_layers:
                        continue
                    save_path = os.path.join(
                        vis_dir,
                        f"step{step_idx:03d}_layer{layer_idx:02d}_attn.png",
                    )
                    _save_attention_fig(
                        step_weights[layer_idx],
                        save_path,
                        step_idx,
                        layer_idx,
                        vis_cross_only=vis_cross_only,
                    )
            else:
                # still drain the buffer so it doesn't grow
                self.mot.get_and_reset_attention_weights()

            latents_video = self.infer_video_scheduler.step(pred_video, step_delta_video, latents_video)
            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)
            latents_video[:, :, 0:1] = first_frame_latents.clone()

        self.mot.disable_record()

        action_out = latents_action[0].detach().to(device="cpu", dtype=torch.float32)
        if test_action_with_infer_action:
            if not torch.allclose(action_out, action_only_out, atol=1e-2, rtol=1e-2):
                max_abs_diff = (action_out - action_only_out).abs().max().item()
                logger.warning(
                    f"Action from infer_joint and infer_action differ with max abs diff {max_abs_diff:.6f}."
                )

        logger.info(f"Attention visualization saved to {vis_dir}")
        return {
            "video": self._decode_latents(latents_video, tiled=tiled),
            "action": action_out,
        }
