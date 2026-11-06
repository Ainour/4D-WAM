"""Opt-in, temporary inference hooks. No model imports or checkpoint changes.

Rows retain module/layer and denoising-call identity. Statistics are reduced on
device; only scalars and small attention profiles are copied to the CPU.
"""
from __future__ import annotations

import math
import os
import time
import torch


SUPPORTED = {
    "ComplementaryBranchFusion", "CameraAwareComplementaryLayer",
    "CommonPrivateLayer", "DisagreementRefinementLayer", "PredictionLevelFusion",
    "RawOmegaRelationEncoder",
}
BRANCHES = ("video_head", "video_left", "video_right", "omega", "common")
ATTENTION_PREFIXES = {
    f"attn_{mode}_{modality}": (mode, modality)
    for mode in ("remove_top", "remove_random", "keep_top", "keep_random")
    for modality in ("video", "spatial", "action")
}
ATTENTION_PREFIXES["attn_identity"] = ("identity", "video")
POSITION_INTERVENTIONS = {"spatial_raw_shift"}


class MechanismRecorder:
    def __init__(self, model, *, intervention="none", layers=None,
                 attention_fraction=None, attention_seed=None):
        if intervention not in {"none", "zero_residual", *ATTENTION_PREFIXES, *POSITION_INTERVENTIONS}:
            raise ValueError(
                "intervention must be none, zero_residual, an attention intervention, "
                "or spatial_raw_shift"
            )
        self.model = model
        self.intervention = intervention
        self.layers = None if layers is None else set(layers)
        self.attention_fraction = float(
            attention_fraction if attention_fraction is not None
            else os.environ.get("FASTWAM_DIAG_ATTN_FRACTION", "0.1")
        )
        self.attention_seed = int(
            attention_seed if attention_seed is not None
            else os.environ.get("FASTWAM_DIAG_ATTN_SEED", "0")
        )
        if not 0.0 < self.attention_fraction <= 1.0:
            raise ValueError("attention_fraction must be in (0, 1]")
        self.rows = []
        self.handles = []
        self.calls = {}
        self.matched = []
        self._attention_root = None
        self.position_shift = None
        self.position_grid = None
        self.position_calls = 0

    def __enter__(self):
        root = getattr(self.model, "mot", self.model)
        # Discover first so unsupported interventions cannot partially change a run.
        modules = [(n, m) for n, m in root.named_modules()
                   if type(m).__name__ in SUPPORTED]
        is_attention = self.intervention in ATTENTION_PREFIXES
        if self.intervention in POSITION_INTERVENTIONS:
            aggregator = getattr(getattr(self.model, "vggt", None), "aggregator", None)
            if aggregator is None or not hasattr(aggregator, "register_forward_hook"):
                raise ValueError("spatial_raw_shift requires a hookable model.vggt.aggregator")
            self.position_shift = self._parse_pair(
                os.environ.get("FASTWAM_RAW_POSITION_SHIFT", "1,0"),
                name="FASTWAM_RAW_POSITION_SHIFT",
            )
            self.position_grid = self._parse_pair(
                os.environ.get("FASTWAM_RAW_POSITION_GRID", "24,32"),
                name="FASTWAM_RAW_POSITION_GRID",
            )
            if self.position_shift == (0, 0):
                raise ValueError("spatial_raw_shift needs a non-zero (dy,dx) offset")
            if min(self.position_grid) <= 0:
                raise ValueError("FASTWAM_RAW_POSITION_GRID must be positive")
            if abs(self.position_shift[0]) >= self.position_grid[0] or abs(self.position_shift[1]) >= self.position_grid[1]:
                raise ValueError("Raw spatial shift must be smaller than the configured grid")
            self.handles.append(aggregator.register_forward_hook(self._raw_position_shift_hook))
            self.matched.append("vggt.aggregator.raw_patch_position_shift")
        if self.intervention == "zero_residual" and not modules:
            raise ValueError("This model has no supported residual intervention; refusing a no-op ablation")
        if any(m.training for _, m in modules):
            raise ValueError("MechanismRecorder is evaluation-only; call model.eval() first")
        self.matched = [n for n, _ in modules]
        if is_attention:
            if not hasattr(root, "set_attention_intervention"):
                raise ValueError("This model has no supported action-attention intervention")
            if root.training:
                raise ValueError("MechanismRecorder is evaluation-only; call model.eval() first")
            mode, modality = ATTENTION_PREFIXES[self.intervention]
            root.set_attention_intervention(
                mode=mode, modality=modality, fraction=self.attention_fraction,
                layers=None if self.layers is None else sorted(self.layers),
                seed=self.attention_seed,
            )
            self._attention_root = root
            self.matched.append("mot.action_attention")
        self.started = time.perf_counter()
        for name, module in modules:
            self.handles.append(module.register_forward_hook(self._hook(name), with_kwargs=True))
        perceiver = getattr(self.model, "spatial_perceiver", None)
        if perceiver is not None:
            self.handles.append(perceiver.register_forward_hook(self._representation_hook))
            self.matched.append("spatial_perceiver")
        return self

    @staticmethod
    def _parse_pair(value, *, name):
        try:
            result = tuple(int(part.strip()) for part in str(value).split(","))
        except ValueError as exc:
            raise ValueError(f"{name} must be two comma-separated integers, got {value!r}") from exc
        if len(result) != 2:
            raise ValueError(f"{name} must be two comma-separated integers, got {value!r}")
        return result

    def _raw_position_shift_hook(self, module, args, output):
        del module, args
        if not isinstance(output, tuple) or len(output) != 2:
            raise ValueError("Expected VGGT aggregator output (aggregated_tokens_list, patch_start_idx)")
        token_layers, patch_start = output
        if not isinstance(token_layers, (list, tuple)) or not token_layers:
            raise ValueError("VGGT aggregator returned no token layers")
        tokens = token_layers[-1]
        if not torch.is_tensor(tokens) or tokens.ndim != 4:
            raise ValueError("Expected final VGGT tokens [B,views,tokens,channels]")
        patch_start = int(patch_start)
        height, width = self.position_grid
        patch_tokens = tokens[..., patch_start:, :]
        expected = height * width
        if patch_tokens.shape[-2] != expected:
            raise ValueError(
                f"Raw VGGT patch count {patch_tokens.shape[-2]} does not match "
                f"diagnostic grid {height}x{width}={expected}"
            )
        grid = patch_tokens.reshape(*patch_tokens.shape[:-2], height, width, patch_tokens.shape[-1])
        shifted = torch.roll(grid, shifts=self.position_shift, dims=(-3, -2)).reshape_as(patch_tokens)
        updated = tokens.clone()
        updated[..., patch_start:, :] = shifted
        layers_out = list(token_layers)
        layers_out[-1] = updated
        if isinstance(token_layers, tuple):
            layers_out = tuple(layers_out)
        self.position_calls += 1
        return layers_out, patch_start

    def _representation_hook(self, module, args, output):
        tokens = output[0] if isinstance(output, tuple) else output
        if not torch.is_tensor(tokens) or tokens.ndim != 3:
            return
        with torch.no_grad():
            x = tokens.detach().float()
            # Bound the Gram matrix size; preserve deterministic token coverage.
            idx = torch.linspace(0, x.shape[1] - 1, min(x.shape[1], 256), device=x.device).long()
            x = x[:, idx]
            gram = x @ x.transpose(-1, -2)
            eig = torch.linalg.eigvalsh(gram).clamp_min(0)
            mass = eig.sum(-1, keepdim=True)
            p = eig / mass.clamp_min(1e-12)
            rank = (-(p * p.clamp_min(1e-12).log()).sum(-1)).exp()
            rank = torch.where(mass.squeeze(-1) > 1e-12, rank, torch.zeros_like(rank))
            unit = torch.nn.functional.normalize(x, dim=-1)
            cos = unit @ unit.transpose(-1, -2)
            n = x.shape[1]
            offdiag = (cos.sum((-1, -2)) - cos.diagonal(dim1=-2, dim2=-1).sum(-1)) / max(n * (n - 1), 1)
            values = torch.stack([rank.mean(), offdiag.mean(), x.square().mean().sqrt()]).cpu().tolist()
        call = self.calls.get("spatial_perceiver", 0)
        self.calls["spatial_perceiver"] = call + 1
        self.rows.append({"module": "spatial_perceiver", "kind": type(module).__name__, "call": call,
                          "metrics": dict(zip(("token_effective_rank", "token_offdiag_cosine", "token_rms"), values),
                                          token_count=int(tokens.shape[1]), sampled_tokens=n), "profiles": {}})

    def __exit__(self, *exc):
        try:
            for handle in self.handles:
                handle.remove()
            self.handles.clear()
        finally:
            if self._attention_root is not None:
                self._attention_root.clear_attention_intervention()
                self._attention_root = None
            self.wall_seconds = time.perf_counter() - self.started

    def _hook(self, name):
        def hook(module, args, kwargs, output):
            kind = type(module).__name__
            result, info = output
            call = self.calls.get(name, 0)
            self.calls[name] = call + 1
            index = next((int(s) for s in reversed(name.split(".")) if s.isdigit()), None)
            selected = self.layers is None or index is None or index in self.layers
            base = None
            if kind == "PredictionLevelFusion":
                base = args[3] if len(args) > 3 else kwargs["base_prediction"]
                residual = result - base
            elif kind == "RawOmegaRelationEncoder":
                base = (args[0] if args else kwargs["raw"]).to(result)
                residual = result - base
                info = {"relation_residual": residual}
            else:
                residual = result
            if selected:
                with torch.no_grad():
                    stats = {"residual_rms": residual.detach().float().square().mean().sqrt()}
                    profiles = {}
                    for key, value in info.items():
                        if not torch.is_tensor(value):
                            continue
                        x = value.detach().float()
                        if "attn" in key and x.ndim >= 2:
                            p = x.clamp_min(0)
                            p = p / p.sum(-1, keepdim=True).clamp_min(1e-12)
                            entropy = -(p * p.clamp_min(1e-12).log()).sum(-1)
                            stats[key + "/entropy_norm"] = entropy.mean() / max(math.log(p.shape[-1]), 1e-12)
                            k = max(1, math.ceil(p.shape[-1] * .1))
                            stats[key + "/top10pct_mass"] = p.topk(k, dim=-1).values.sum(-1).mean()
                            # Fixed-size pooled maps only; avoid copying full per-head tensors.
                            if p.shape[-1] <= 1024:
                                profiles[key] = p.reshape(-1, p.shape[-1]).mean(0).cpu().tolist()
                        else:
                            stats[key + "/mean"] = x.mean()
                            stats[key + "/rms"] = x.square().mean().sqrt()
                            stats[key + "/std"] = x.std(unbiased=False)
                    if "gates" in info:
                        for i, branch in enumerate(BRANCHES):
                            stats["gate/" + branch] = info["gates"][..., i].float().mean()
                    if kind == "PredictionLevelFusion":
                        for branch in ("video", "spatial"):
                            weighted = info["prediction_weight_" + branch][..., None] * info["prediction_correction_" + branch]
                            stats["weighted_contribution/" + branch] = weighted.float().square().mean().sqrt()
                    if base is not None:
                        stats["base_rms"] = base.detach().float().square().mean().sqrt()
                    values = torch.stack(list(stats.values())).cpu().tolist()
                    self.rows.append({"module": name, "kind": kind, "call": call,
                                      "metrics": dict(zip(stats, values)), "profiles": profiles})
            if self.intervention == "zero_residual":
                # For fusion/relation return the original base. Other supported
                # modules return only a correction, so zero that correction.
                return (base if base is not None else torch.zeros_like(result)), output[1]
            return None  # observational hooks must leave the original object untouched
        return hook

    def payload(self, *, step):
        payload = {"step": int(step), "intervention": self.intervention,
                "attention_fraction": self.attention_fraction,
                "attention_seed": self.attention_seed,
                "layers": None if self.layers is None else sorted(self.layers),
                "wall_seconds_including_diagnostics": self.wall_seconds,
                "matched_modules": self.matched, "rows": self.rows}
        if self.position_shift is not None:
            payload["raw_position_shift_dy_dx"] = list(self.position_shift)
            payload["raw_position_grid_hw"] = list(self.position_grid)
            payload["raw_position_shift_aggregator_calls"] = int(self.position_calls)
        return payload
