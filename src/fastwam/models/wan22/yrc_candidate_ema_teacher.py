"""EMA state and exact noisy-input replay for the candidate-attention variant."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import inspect
from typing import Any, Iterator

import torch
from torch import nn

from .yrc_attention_candidate import ema_momentum


def detached_tree(value: Any) -> Any:
    """Detach captured forward inputs without retaining the student's graph."""
    if isinstance(value, torch.Tensor):
        return value.detach()
    if isinstance(value, dict):
        return {key: detached_tree(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(detached_tree(item) for item in value)
    if isinstance(value, list):
        return [detached_tree(item) for item in value]
    return value


@contextmanager
def capture_pre_dit_inputs(model: nn.Module) -> Iterator[dict[str, Any]]:
    """Temporarily observe ONLY this instance's pre-DiT inputs and raw Omega.

    Baseline training_loss remains the sole implementation of noise sampling,
    encoders, targets and losses. Replay uses its exact noisy video/action/future
    tensors, rather than sampling a second set or reusing student hidden states.
    """
    captured: dict[str, Any] = {}
    restorations = []
    hook = None
    missing = object()
    try:
        for name, expert in model.mot.mixtures.items():
            original = expert.pre_dit
            previous = expert.__dict__.get("pre_dit", missing)
            signature = inspect.signature(original)

            def record(*args, _name=name, _original=original, _signature=signature, **kwargs):
                if _name in captured:
                    raise RuntimeError(f"Expected exactly one {_name}.pre_dit call per batch.")
                bound = _signature.bind(*args, **kwargs)
                bound.apply_defaults()
                captured[_name] = detached_tree(dict(bound.arguments))
                return _original(*args, **kwargs)

            expert.pre_dit = record
            restorations.append((expert, previous))

        def capture_raw(_module, args):
            # Baseline encodes current first, then future. Only current is
            # recomputed with EMA GridPool; noisy future is replayed identically.
            if "raw_current" not in captured:
                captured["raw_current"] = args[0].detach()

        hook = model.spatial_perceiver.register_forward_pre_hook(capture_raw)
        yield captured
    finally:
        if hook is not None:
            hook.remove()
        for expert, previous in restorations:
            if previous is missing:
                delattr(expert, "pre_dit")
            else:
                expert.pre_dit = previous


class CandidateTeacher(nn.Module):
    """Separate EMA of all trainable input/attention modules, no frozen encoders.

    FP32 weights are intentional: repeated small EMA updates to bf16 weights
    can round to zero. Autocast supplies the online compute dtype at forward.
    No teacher parameter enters the online optimizer or DeepSpeed model tree.
    """

    def __init__(self, online: nn.Module):
        super().__init__()
        self.mot = deepcopy(online.mot).float()
        self.spatial_perceiver = deepcopy(online.spatial_perceiver).float()
        self.proprio_encoder = deepcopy(online.proprio_encoder)
        if self.proprio_encoder is not None:
            self.proprio_encoder.float()
        self.requires_grad_(False)
        self.eval()
        self.mot.candidate_capture = None
        self.mot.candidate_maps = {}
        self.mot.disable_record()

    @torch.no_grad()
    def forward(
        self,
        captured: dict[str, Any],
        sample: dict[str, Any],
        attention_mask: torch.Tensor,
        layout: tuple[int, int, int, int],
        compute_dtype: torch.dtype,
    ) -> dict[int, torch.Tensor]:
        if not {"video", "action", "spatial", "raw_current"} <= captured.keys():
            raise RuntimeError("Incomplete teacher pre-DiT input capture.")
        self.eval()
        video_len, current_len, future_len, action_len = layout
        self.mot.set_candidate_layout(
            video_len, current_len, future_len, action_len,
            self.mot.candidate_video_hw[0] * self.mot.candidate_video_hw[1],
        )
        self.mot.candidate_maps = {}
        self.mot.candidate_capture = "video"
        device = captured["raw_current"].device
        use_autocast = compute_dtype in {torch.bfloat16, torch.float16}
        try:
            with torch.autocast(device_type=device.type, dtype=compute_dtype, enabled=use_autocast):
                inputs = {name: dict(captured[name]) for name in ("video", "action", "spatial")}
                if self.proprio_encoder is not None:
                    if sample.get("proprio") is None:
                        raise ValueError("EMA teacher requires proprio when the online model does.")
                    proprio = sample["proprio"][:, 0].to(device=device, dtype=compute_dtype)
                    token = self.proprio_encoder(proprio.unsqueeze(1))
                    for args in inputs.values():
                        context = args.get("context")
                        if context is not None:
                            # build_inputs appends one proprio token at the end.
                            args["context"] = torch.cat(
                                (context[:, :-1], token.to(context.dtype)), dim=1
                            )

                spatial = inputs["spatial"]["tokens"]
                current = self.spatial_perceiver(captured["raw_current"]).to(spatial.dtype)
                if current.shape[1] != current_len:
                    raise ValueError("EMA GridPool has a different token layout.")
                inputs["spatial"]["tokens"] = torch.cat((current, spatial[:, current_len:]), dim=1)
                prepared = {
                    name: self.mot.mixtures[name].pre_dit(**args)
                    for name, args in inputs.items()
                }
                embeds = {
                    "video": prepared["video"]["tokens"],
                    "action": prepared["action"]["tokens"],
                    "spatial": inputs["spatial"]["tokens"],
                }
                self.mot(
                    embeds_all=embeds,
                    attention_mask=attention_mask,
                    freqs_all={name: pre["freqs"] for name, pre in prepared.items()},
                    context_all={
                        name: {"context": pre["context"], "mask": pre["context_mask"]}
                        if "context" in pre else None
                        for name, pre in prepared.items()
                    },
                    t_mod_all={name: pre["t_mod"] for name, pre in prepared.items()},
                )
                return dict(self.mot.candidate_maps)
        finally:
            self.mot.candidate_capture = None
            self.mot.candidate_maps = {}


class CandidateEMA:
    """External checkpointable EMA owner, registered with Accelerate separately."""

    def __init__(self, online: nn.Module, total_steps: int, initial: float, final: float):
        ema_momentum(0, total_steps, initial, final)
        self.teacher = CandidateTeacher(online)
        self.total_steps = int(total_steps)
        self.initial = float(initial)
        self.final = float(final)
        self.updates = 0
        self.last_momentum = self.initial
        self.signature: dict[str, Any] = {}

    @staticmethod
    def online_modules(online: nn.Module) -> dict[str, nn.Module]:
        modules = {"mot": online.mot, "spatial_perceiver": online.spatial_perceiver}
        if online.proprio_encoder is not None:
            modules["proprio_encoder"] = online.proprio_encoder
        return modules

    @torch.no_grad()
    def update(self, online: nn.Module) -> None:
        """Call once AFTER a successful optimizer step and ZeRO parameter sync."""
        decay = ema_momentum(self.updates, self.total_steps, self.initial, self.final)
        for name, source in self.online_modules(online).items():
            target = getattr(self.teacher, name)
            source_params = dict(source.named_parameters())
            target_params = dict(target.named_parameters())
            if source_params.keys() != target_params.keys():
                raise RuntimeError(f"EMA parameter mismatch in {name}.")
            for key, parameter in target_params.items():
                parameter.lerp_(source_params[key].detach().to(parameter.dtype), 1.0 - decay)
            # Buffers are model state, not optimized parameters; copy exactly.
            source_buffers = dict(source.named_buffers())
            for key, buffer in target.named_buffers():
                buffer.copy_(source_buffers[key])
        self.updates += 1
        self.last_momentum = decay

    @torch.no_grad()
    def reset_from_online(self, online: nn.Module) -> None:
        for name, module in self.online_modules(online).items():
            getattr(self.teacher, name).load_state_dict(module.state_dict(), strict=True)
        self.updates = 0
        self.last_momentum = self.initial

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "teacher": self.teacher.state_dict(),
            "updates": self.updates,
            "total_steps": self.total_steps,
            "initial": self.initial,
            "final": self.final,
            "last_momentum": self.last_momentum,
            "signature": self.signature,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("version") != 1:
            raise ValueError("Unsupported candidate EMA checkpoint version.")
        if state.get("signature") != self.signature:
            raise ValueError("Candidate supervision configuration differs from EMA checkpoint.")
        for name in ("total_steps", "initial", "final"):
            if state[name] != getattr(self, name):
                raise ValueError(f"EMA resume {name} differs from the saved configuration.")
        if int(state["updates"]) < 0:
            raise ValueError("EMA checkpoint has a negative update count.")
        self.teacher.load_state_dict(state["teacher"], strict=True)
        self.teacher.requires_grad_(False)
        self.teacher.eval()
        self.updates = int(state["updates"])
        self.last_momentum = float(state["last_momentum"])
