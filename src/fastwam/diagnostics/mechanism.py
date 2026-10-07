"""Opt-in, temporary inference hooks. No model imports or checkpoint changes.

Rows retain module/layer and denoising-call identity. Statistics are reduced on
device; only scalars and small attention profiles are copied to the CPU.
"""
from __future__ import annotations

import math
import time
import torch


SUPPORTED = {
    "ComplementaryBranchFusion", "CameraAwareComplementaryLayer",
    "CommonPrivateLayer", "DisagreementRefinementLayer", "PredictionLevelFusion",
    "RawOmegaRelationEncoder",
}
BRANCHES = ("video_head", "video_left", "video_right", "omega", "common")


class MechanismRecorder:
    def __init__(self, model, *, intervention="none", layers=None):
        if intervention not in {"none", "zero_residual"}:
            raise ValueError("intervention must be none or zero_residual")
        self.model = model
        self.intervention = intervention
        self.layers = None if layers is None else set(layers)
        self.rows = []
        self.handles = []
        self.calls = {}
        self.matched = []

    def __enter__(self):
        root = getattr(self.model, "mot", self.model)
        # Discover first so unsupported interventions cannot partially change a run.
        modules = [(n, m) for n, m in root.named_modules()
                   if type(m).__name__ in SUPPORTED]
        if self.intervention != "none" and not modules:
            raise ValueError("This model has no supported residual intervention; refusing a no-op ablation")
        if any(m.training for _, m in modules):
            raise ValueError("MechanismRecorder is evaluation-only; call model.eval() first")
        self.matched = [n for n, _ in modules]
        self.started = time.perf_counter()
        for name, module in modules:
            self.handles.append(module.register_forward_hook(self._hook(name), with_kwargs=True))
        perceiver = getattr(self.model, "spatial_perceiver", None)
        if perceiver is not None:
            self.handles.append(perceiver.register_forward_hook(self._representation_hook))
            self.matched.append("spatial_perceiver")
        return self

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
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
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
        return {"step": int(step), "intervention": self.intervention,
                "wall_seconds_including_diagnostics": self.wall_seconds,
                "matched_modules": self.matched, "rows": self.rows}
