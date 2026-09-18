"""Train SpatialPerceiverVAE to reconstruct frozen VGGT patch tokens."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from accelerate import Accelerator
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from fastwam.models.wan22.yrc_spatial_perceiver import SpatialPerceiverVAE
from fastwam.models.wan22.yrc_vggt_loader import load_vggt
from fastwam.utils.fs import ensure_dir
from fastwam.utils.logging_config import get_logger
from fastwam.utils.pytorch_utils import set_global_seed
from fastwam.utils.samplers import ResumableEpochSampler

logger = get_logger(__name__)


class PerceiverVAETrainer:
    def __init__(self, train_dataset, val_dataset=None, *, cfg: DictConfig):
        self.cfg = cfg
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset

        self.output_dir = str(cfg.output_dir)
        self.learning_rate = float(cfg.learning_rate)
        self.weight_decay = float(cfg.weight_decay)
        self.batch_size = int(cfg.batch_size)
        self.num_workers = int(cfg.num_workers)
        self.num_epochs = int(cfg.num_epochs)
        self.max_steps = None if cfg.max_steps is None else int(cfg.max_steps)
        self.log_every = int(cfg.log_every)
        self.save_every = int(cfg.save_every)
        self.eval_every = int(cfg.eval_every)
        self.gradient_accumulation_steps = int(cfg.gradient_accumulation_steps)
        self.max_grad_norm = float(cfg.max_grad_norm)
        self.seed = int(cfg.seed)
        self.frames_per_sample = str(cfg.get("frames_per_sample", "first_last"))
        self.kl_beta = float(cfg.get("kl_beta", 1e-4))
        self.cosine_weight = float(cfg.get("cosine_weight", 0.5))

        mixed_precision = str(cfg.mixed_precision).strip().lower()
        if mixed_precision not in {"no", "fp16", "bf16"}:
            raise ValueError(f"Unsupported mixed_precision: {cfg.mixed_precision}")

        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            mixed_precision=mixed_precision,
            step_scheduler_with_optimizer=False,
        )
        worker_init_fn = set_global_seed(self.seed, get_worker_init_fn=True)

        model_cfg = cfg.model
        dtype = torch.bfloat16 if mixed_precision == "bf16" else (
            torch.float16 if mixed_precision == "fp16" else torch.float32
        )
        self.torch_dtype = dtype

        self.vggt = load_vggt(
            model_cfg.vggt_pretrained_path,
            vggt_type=str(model_cfg.get("vggt_type", "auto")),
        )
        self.vggt.eval()
        self.vggt.requires_grad_(False)

        self.model = SpatialPerceiverVAE(
            dim=int(model_cfg.get("spatial_feature_dim", 2048)),
            encoder_depth=int(model_cfg.get("spatial_perceiver_depth", 6)),
            decoder_depth=int(model_cfg.get("decoder_depth", 4)),
            dim_head=int(model_cfg.get("spatial_perceiver_dim_head", 64)),
            heads=int(model_cfg.get("spatial_perceiver_heads", 8)),
            num_latents=int(model_cfg.get("spatial_perceiver_num_latents", 64)),
            max_num_patches=int(model_cfg.get("max_num_patches", 2048)),
            ff_mult=4,
            use_vae=bool(model_cfg.get("use_vae", True)),
        )

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.95),
        )

        self.train_sampler = ResumableEpochSampler(
            dataset=self.train_dataset,
            seed=self.seed,
            batch_size=self.batch_size,
            num_processes=self.accelerator.num_processes,
        )
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            sampler=self.train_sampler,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=True,
            worker_init_fn=worker_init_fn,
        )
        self.val_loader = None
        if self.val_dataset is not None:
            self.val_loader = DataLoader(
                self.val_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=min(2, self.num_workers),
                pin_memory=torch.cuda.is_available(),
                drop_last=False,
            )

        steps_per_epoch = max(1, len(self.train_loader))
        if self.max_steps is not None:
            total_steps = int(self.max_steps)
        else:
            total_steps = steps_per_epoch * self.num_epochs
        self.max_steps = max(1, int(total_steps))
        self.steps_per_epoch = steps_per_epoch
        logger.info(
            "Schedule: steps_per_epoch≈%d num_epochs=%d -> max_steps=%d",
            steps_per_epoch,
            self.num_epochs,
            self.max_steps,
        )
        if self.max_steps > 200_000:
            logger.warning(
                "Large schedule (max_steps=%d ≈ %.1f epochs of %d steps). "
                "Override with max_steps=... if this is unintentional.",
                self.max_steps,
                self.max_steps / max(1, steps_per_epoch),
                steps_per_epoch,
            )
        self.scheduler = self._build_scheduler(total_steps=self.max_steps, start_step=0)

        (
            self.model,
            self.optimizer,
            self.train_loader,
            self.scheduler,
        ) = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.scheduler
        )
        self.vggt = self.vggt.to(self.accelerator.device)
        if self.val_loader is not None:
            self.val_loader = self.accelerator.prepare(self.val_loader)

        self.global_step = 0
        self.epoch = 0

        ensure_dir(self.output_dir)
        self.weights_dir = os.path.join(self.output_dir, "checkpoints", "weights")
        ensure_dir(self.weights_dir)
        if self.accelerator.is_main_process:
            with open(Path(self.output_dir) / "config.yaml", "w") as f:
                OmegaConf.save(OmegaConf.to_container(cfg, resolve=True), f)

        resume = cfg.get("resume")
        if resume:
            self._load_resume(str(resume))

        logger.info(
            "PerceiverVAETrainer ready: steps=%d batch=%d use_vae=%s kl_beta=%s device=%s",
            self.max_steps,
            self.batch_size,
            bool(model_cfg.get("use_vae", True)),
            self.kl_beta,
            self.accelerator.device,
        )

    def _select_frames(self, vggt_images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            vggt_images: [B, T, C, H, W]
        Returns:
            frames: [B*, C, H, W]
        """
        if vggt_images.ndim != 5:
            raise ValueError(f"Expected vggt_image_is_pad [B,T,C,H,W], got {tuple(vggt_images.shape)}")
        mode = self.frames_per_sample
        if mode == "first":
            return vggt_images[:, 0]
        if mode == "last":
            return vggt_images[:, -1]
        if mode == "first_last":
            return torch.cat([vggt_images[:, 0], vggt_images[:, -1]], dim=0)
        if mode == "random":
            b, t = vggt_images.shape[:2]
            idx = torch.randint(0, t, (b,), device=vggt_images.device)
            return vggt_images[torch.arange(b, device=vggt_images.device), idx]
        raise ValueError(f"Unknown frames_per_sample={mode!r}")

    @torch.no_grad()
    def _encode_vggt(self, frames: torch.Tensor) -> torch.Tensor:
        """frames [B,C,H,W] -> patch tokens [B,N,D]."""
        imgs = frames.unsqueeze(1).to(device=self.accelerator.device)
        # VGGT aggregator prefers fp32
        imgs_f = imgs.float()
        aggregated_tokens_list, ps_idx = self.vggt.aggregator(imgs_f)
        spatial_raw = aggregated_tokens_list[-1][:, 0, ps_idx:, :]
        return spatial_raw

    def _forward_loss(self, batch) -> dict:
        frames = self._select_frames(batch["vggt_image_is_pad"])
        with torch.no_grad():
            target = self._encode_vggt(frames)
        target = target.to(dtype=self.torch_dtype)

        outputs = self.model(target, sample=bool(self.model.training))
        recon = outputs["recon"]
        loss_recon = SpatialPerceiverVAE.recon_loss(
            recon, target, cosine_weight=self.cosine_weight
        )
        loss_kl = torch.zeros((), device=recon.device, dtype=torch.float32)
        if outputs["logvar"] is not None and self.kl_beta > 0:
            loss_kl = SpatialPerceiverVAE.kl_loss(outputs["mu"], outputs["logvar"])
        loss = loss_recon + self.kl_beta * loss_kl
        return {
            "loss": loss,
            "loss_recon": loss_recon.detach(),
            "loss_kl": loss_kl.detach(),
        }

    def train(self):
        self.model.train()
        self.vggt.eval()
        while self.global_step < self.max_steps and self.epoch < self.num_epochs:
            self.train_sampler.set_epoch(self.epoch)
            for batch in self.train_loader:
                if self.global_step >= self.max_steps:
                    break
                with self.accelerator.accumulate(self.model):
                    metrics = self._forward_loss(batch)
                    self.accelerator.backward(metrics["loss"])
                    if self.accelerator.sync_gradients and self.max_grad_norm > 0:
                        self.accelerator.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)

                if self.accelerator.sync_gradients:
                    self.global_step += 1
                    if self.global_step % self.log_every == 0 and self.accelerator.is_main_process:
                        logger.info(
                            "step=%d epoch=%d loss=%.6f recon=%.6f kl=%.6f lr=%.2e",
                            self.global_step,
                            self.epoch,
                            float(metrics["loss"].detach().item()),
                            float(metrics["loss_recon"].item()),
                            float(metrics["loss_kl"].item()),
                            float(self.scheduler.get_last_lr()[0]),
                        )
                    if self.global_step % self.save_every == 0:
                        self.save_checkpoint(tag=f"step_{self.global_step:07d}")
                    if self.val_loader is not None and self.global_step % self.eval_every == 0:
                        self.evaluate()
            self.epoch += 1

        self.save_checkpoint(tag="final")
        logger.info("PerceiverVAE training finished at step=%d", self.global_step)

    @torch.no_grad()
    def evaluate(self):
        if self.val_loader is None:
            return
        was_training = self.model.training
        self.model.eval()
        total = 0.0
        count = 0
        for i, batch in enumerate(self.val_loader):
            if i >= 20:
                break
            metrics = self._forward_loss(batch)
            total += float(metrics["loss"].item())
            count += 1
        if self.accelerator.is_main_process and count > 0:
            logger.info("eval step=%d val_loss=%.6f (n=%d)", self.global_step, total / count, count)
        if was_training:
            self.model.train()

    def _unwrap(self) -> SpatialPerceiverVAE:
        return self.accelerator.unwrap_model(self.model)

    def _build_scheduler(self, *, total_steps: int, start_step: int = 0):
        """Cosine schedule over `total_steps`, optionally skipping already-done `start_step`."""
        remaining = max(1, int(total_steps) - int(start_step))
        full_warmup = max(1, int(total_steps * 0.05))
        if start_step >= full_warmup:
            # Past warmup: cosine over the remaining budget.
            return CosineAnnealingLR(self.optimizer, T_max=remaining)
        warmup_left = full_warmup - start_step
        cosine_steps = max(1, remaining - warmup_left)
        return SequentialLR(
            self.optimizer,
            schedulers=[
                LinearLR(self.optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_left),
                CosineAnnealingLR(self.optimizer, T_max=cosine_steps),
            ],
            milestones=[warmup_left],
        )

    def save_checkpoint(self, tag: str):
        self.accelerator.wait_for_everyone()
        if not self.accelerator.is_main_process:
            return
        model = self._unwrap()
        path = os.path.join(self.weights_dir, f"perceiver_vae_{tag}.pt")
        payload = {
            "spatial_perceiver": model.encoder_state_dict(),
            "perceiver_vae": model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "global_step": self.global_step,
            "epoch": self.epoch,
            "config": {
                "num_latents": model.num_latents,
                "dim": model.dim,
                "use_vae": model.use_vae,
                "kl_beta": self.kl_beta,
            },
        }
        torch.save(payload, path)
        # Convenience alias for FastWAMFuture: only encoder under a stable name
        encoder_only = os.path.join(self.weights_dir, f"spatial_perceiver_{tag}.pt")
        torch.save({"spatial_perceiver": model.encoder_state_dict()}, encoder_only)
        meta = {
            "latest": path,
            "encoder_only": encoder_only,
            "global_step": self.global_step,
        }
        with open(os.path.join(self.weights_dir, "latest.json"), "w") as f:
            json.dump(meta, f, indent=2)
        logger.info("Saved perceiver VAE checkpoint: %s", path)

    def _load_resume(self, path: str):
        ckpt = torch.load(path, map_location="cpu")
        model = self._unwrap()
        if "perceiver_vae" in ckpt:
            model.load_state_dict(ckpt["perceiver_vae"], strict=True)
        elif "spatial_perceiver" in ckpt:
            model.encoder.load_state_dict(ckpt["spatial_perceiver"], strict=True)
            logger.warning("Resume loaded encoder only from %s", path)
        else:
            raise ValueError(f"Unrecognized checkpoint keys: {list(ckpt.keys())}")
        self.global_step = int(ckpt.get("global_step", 0))
        self.epoch = int(ckpt.get("epoch", 0))

        if "optimizer" in ckpt and "scheduler" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
            self.scheduler.load_state_dict(ckpt["scheduler"])
            logger.info(
                "Resumed weights+optimizer+scheduler from %s at step=%d epoch=%d",
                path,
                self.global_step,
                self.epoch,
            )
        else:
            # Old ckpts (weights-only): rebuild LR schedule for the remaining steps.
            self.scheduler = self._build_scheduler(
                total_steps=self.max_steps, start_step=self.global_step
            )
            logger.warning(
                "Resume ckpt has no optimizer/scheduler; loaded weights only and "
                "rebuilt LR schedule for remaining steps (%d -> %d) from %s",
                self.global_step,
                self.max_steps,
                path,
            )
