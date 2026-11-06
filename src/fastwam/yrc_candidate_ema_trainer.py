"""Opt-in EMA lifecycle and zero-warm-up scheduler for CandidateEMA only."""

from __future__ import annotations

from .yrc_trainer_dit import Wan22Trainer


class CandidateEMATrainer(Wan22Trainer):
    def __init__(self, model, train_dataset, val_dataset=None, *, cfg):
        # Copy before DeepSpeed attaches hooks. Inference construction allocates
        # no teacher. The actual horizon is set before checkpoint resume below.
        model.initialize_candidate_ema(total_steps=1)
        super().__init__(model, train_dataset, val_dataset, cfg=cfg)

    def _build_scheduler(self, scheduler_type, total_train_steps: int, warmup_steps: int = 0):
        return super()._build_scheduler(scheduler_type, total_train_steps, warmup_steps=0)

    def _resume_or_load_checkpoint(self):
        plugin = self.accelerator.state.deepspeed_plugin
        if plugin is not None:
            stage = plugin.deepspeed_config.get("zero_optimization", {}).get("stage", 0)
            if stage not in (0, 1, 2):
                raise ValueError("Candidate EMA supports replicated parameters (ZeRO 0/1/2), not ZeRO 3.")
        model = self.accelerator.unwrap_model(self.model)
        ema = model._candidate_ema
        ema.total_steps = int(self.max_steps)
        # Accelerator/DeepSpeed may have broadcast online initialization.
        ema.reset_from_online(model)
        self.accelerator.register_for_checkpointing(ema)
        super()._resume_or_load_checkpoint()
