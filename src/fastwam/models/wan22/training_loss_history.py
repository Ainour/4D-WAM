def training_loss(self, sample, tiled: bool = False):
    inputs = self.build_inputs(sample, tiled=tiled)

    input_latents = inputs["input_latents"]
    batch_size = input_latents.shape[0]

    context = inputs["context"]
    context_mask = inputs["context_mask"]
    action = inputs["action"]
    action_is_pad = inputs["action_is_pad"]
    image_is_pad = inputs["image_is_pad"]

    video_cond_mask = inputs.get("video_cond_mask", None)
    if video_cond_mask is None and hasattr(sample, "get"):
        video_cond_mask = sample.get("video_cond_mask", None)

    def _as_batched_bool(mask, name, device):
        if mask is None:
            return None
        if not torch.is_tensor(mask):
            mask = torch.as_tensor(mask)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        if mask.ndim != 2:
            raise ValueError(f"`{name}` must be [B, T] or [T], got {tuple(mask.shape)}")
        if mask.shape[0] != batch_size:
            if batch_size % mask.shape[0] == 0:
                repeat = batch_size // mask.shape[0]
                mask = mask.repeat_interleave(repeat, dim=0)
            else:
                raise ValueError(f"`{name}` batch mismatch: {mask.shape[0]} vs {batch_size}")
        return mask.to(device=device, dtype=torch.bool)

    def _frame_mask_to_latent_mask(frame_mask, latent_t):
        if frame_mask is None:
            return None
        if frame_mask.shape[1] == latent_t:
            return frame_mask

        expected_frames = 4 * (latent_t - 1) + 1
        if frame_mask.shape[1] != expected_frames:
            raise ValueError(
                f"Cannot map frame mask length {frame_mask.shape[1]} to latent length {latent_t}; "
                f"expected raw frame length {expected_frames}."
            )

        latent_mask = torch.zeros(
            frame_mask.shape[0],
            latent_t,
            device=frame_mask.device,
            dtype=torch.bool,
        )
        latent_mask[:, 0] = frame_mask[:, 0]
        for i in range(1, latent_t):
            start = 1 + (i - 1) * 4
            latent_mask[:, i] = frame_mask[:, start:start + 4].any(dim=1)
        return latent_mask

    video_cond_mask = _as_batched_bool(video_cond_mask, "video_cond_mask", input_latents.device)

    noise_video = torch.randn_like(input_latents)
    timestep_video = self.train_video_scheduler.sample_training_t(
        batch_size=batch_size,
        device=self.device,
        dtype=input_latents.dtype,
    )
    latents = self.train_video_scheduler.add_noise(input_latents, noise_video, timestep_video)
    target_video = self.train_video_scheduler.training_target(input_latents, noise_video, timestep_video)

    if video_cond_mask is not None:
        latent_cond_mask = _frame_mask_to_latent_mask(video_cond_mask, input_latents.shape[2])
        latents = torch.where(
            latent_cond_mask[:, None, :, None, None],
            input_latents,
            latents,
        )
    elif inputs["first_frame_latents"] is not None:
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

    attention_mask = self._build_mot_attention_mask(
        video_seq_len=video_tokens.shape[1],
        action_seq_len=action_tokens.shape[1],
        video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
        device=video_tokens.device,
    )

    tokens_out = self.mot(
        embeds_all={
            "video": video_tokens,
            "action": action_tokens,
        },
        attention_mask=attention_mask,
        freqs_all={
            "video": video_pre["freqs"],
            "action": action_pre["freqs"],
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
        },
    )

    pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
    pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)

    if video_cond_mask is not None:
        image_is_pad_bool = _as_batched_bool(image_is_pad, "image_is_pad", video_cond_mask.device)
        if image_is_pad_bool.shape != video_cond_mask.shape:
            raise ValueError(
                f"`image_is_pad` shape {tuple(image_is_pad_bool.shape)} does not match "
                f"`video_cond_mask` shape {tuple(video_cond_mask.shape)}."
            )
        video_loss_is_pad = image_is_pad_bool | video_cond_mask
        include_initial_video_step = True
    else:
        video_loss_is_pad = image_is_pad
        include_initial_video_step = inputs["first_frame_latents"] is None
        if inputs["first_frame_latents"] is not None:
            pred_video = pred_video[:, :, 1:]
            target_video = target_video[:, :, 1:]

    loss_video_per_sample = self._compute_video_loss_per_sample(
        pred_video=pred_video,
        target_video=target_video,
        image_is_pad=video_loss_is_pad,
        include_initial_video_step=include_initial_video_step,
    )

    video_weight = self.train_video_scheduler.training_weight(timestep_video).to(
        loss_video_per_sample.device,
        dtype=loss_video_per_sample.dtype,
    )
    loss_video = (loss_video_per_sample * video_weight).mean()

    action_loss_token = F.mse_loss(
        pred_action.float(),
        target_action.float(),
        reduction="none",
    ).mean(dim=2)

    if action_is_pad is not None:
        valid = (~action_is_pad).to(
            device=action_loss_token.device,
            dtype=action_loss_token.dtype,
        )
        valid_sum = valid.sum(dim=1).clamp(min=1.0)
        action_loss_per_sample = (action_loss_token * valid).sum(dim=1) / valid_sum
    else:
        action_loss_per_sample = action_loss_token.mean(dim=1)

    action_weight = self.train_action_scheduler.training_weight(timestep_action).to(
        action_loss_per_sample.device,
        dtype=action_loss_per_sample.dtype,
    )
    loss_action = (action_loss_per_sample * action_weight).mean()

    loss_total = self.loss_lambda_video * loss_video + self.loss_lambda_action * loss_action
    loss_dict = {
        "loss_video": self.loss_lambda_video * float(loss_video.detach().item()),
        "loss_action": self.loss_lambda_action * float(loss_action.detach().item()),
    }
    return loss_total, loss_dict