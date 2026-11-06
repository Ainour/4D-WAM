#!/usr/bin/env python3
"""Compare attention GEMM cost: direct spatial keys versus preserve-mass.

Direct spatial is one joint attention with spatial tokens in K. Preserve-mass
keeps that attention and adds an action-query score GEMM plus a spatial-current
value correction. Prefill is identical. The extra cost is only on the layers
that apply the mass-preserving rewrite, which is all 30 for all_preserve_mass.

Example:
  python scripts/compare_spatial_compute_cost.py
  python scripts/compare_spatial_compute_cost.py --benchmark --device cuda
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from fastwam.models.wan22.yrc_spatial_compute_cost import (
    AttentionLayout,
    GemmCost,
    add_cost,
    direct_spatial_cost,
    one_inference_cost,
    preserve_mass_extra_cost,
    robotwin_mix5_layouts,
    scale_cost,
    spatial_key_marginal_cost,
)


HEADS = 24
DIM = 128
LAYERS = 30
INFER_STEPS = 10


@dataclass(frozen=True)
class PhaseReport:
    name: str
    calls: int
    direct: GemmCost
    extra: GemmCost

    @property
    def preserve(self) -> GemmCost:
        return add_cost(self.direct, self.extra)


def _phase(
    layout: AttentionLayout,
    *,
    calls: int,
    batch: int,
    preserve_layers: int,
) -> PhaseReport:
    direct = scale_cost(
        direct_spatial_cost(layout, batch=batch, heads=HEADS, dim=DIM),
        calls,
    )
    extra_one = preserve_mass_extra_cost(layout, batch=batch, heads=HEADS, dim=DIM)
    # Prefill has no action queries, so the rewrite does not run.
    extra_calls = calls * preserve_layers // LAYERS if layout.action_queries else 0
    return PhaseReport(layout.name, calls, direct, scale_cost(extra_one, extra_calls))


def build_report(*, batch: int, spatial_tokens: int, preserve_layers: int) -> list[PhaseReport]:
    layouts = robotwin_mix5_layouts(spatial_tokens=spatial_tokens)
    return [
        _phase(layouts["train_joint"], calls=LAYERS, batch=batch, preserve_layers=preserve_layers),
        _phase(layouts["infer_prefill"], calls=LAYERS, batch=batch, preserve_layers=preserve_layers),
        _phase(
            layouts["infer_action"],
            calls=LAYERS * INFER_STEPS,
            batch=batch,
            preserve_layers=preserve_layers,
        ),
    ]


def _gflops(flops: int) -> float:
    return flops / 1e9


def _pct(extra: int, base: int) -> float:
    if base == 0:
        return 0.0
    return 100.0 * extra / base


def format_one_inference(*, batch: int, spatial_tokens: int, preserve_layers: int) -> str:
    cost = one_inference_cost(
        batch=batch,
        spatial_tokens=spatial_tokens,
        preserve_layers=preserve_layers,
        layers=LAYERS,
        denoise_steps=INFER_STEPS,
    )
    direct = cost["direct"].gemm_flops
    extra = cost["extra"].gemm_flops
    return "\n".join(
        [
            "One infer_action: prefill once, then "
            f"{INFER_STEPS} denoise steps, batch {batch}.",
            "Attention GEMM only. Multiply-add counts as 2 FLOPs.",
            f"direct spatial     {_gflops(direct):8.3f} GFLOPs",
            f"preserve-mass      {_gflops(direct + extra):8.3f} GFLOPs",
            f"preserve-mass extra {_gflops(extra):8.3f} GFLOPs ({_pct(extra, direct):.2f}%)",
        ]
    )


def format_report(phases: list[PhaseReport], *, spatial_tokens: int, preserve_layers: int) -> str:
    layouts = robotwin_mix5_layouts(spatial_tokens=spatial_tokens)
    lines = [
        "Attention GEMM cost, multiply-add = 2 FLOPs.",
        (
            f"heads={HEADS} dim={DIM} layers={LAYERS} "
            f"preserve_layers={preserve_layers} spatial_tokens={spatial_tokens}"
        ),
        (
            "train video "
            f"{layouts['train_joint'].video_keys}, infer video "
            f"{layouts['infer_action'].video_keys}, action "
            f"{layouts['infer_action'].action_queries}, "
            f"spatial current/future {spatial_tokens}/{spatial_tokens}"
        ),
        "",
        f"{'phase':<16} {'calls':>6} {'direct GFLOPs':>14} {'extra GFLOPs':>13} {'overhead':>9}",
    ]
    for phase in phases:
        lines.append(
            f"{phase.name:<16} {phase.calls:6d} "
            f"{_gflops(phase.direct.gemm_flops):14.3f} "
            f"{_gflops(phase.extra.gemm_flops):13.3f} "
            f"{_pct(phase.extra.gemm_flops, phase.direct.gemm_flops):8.2f}%"
        )
    infer = add_cost(phases[1].direct, phases[2].direct)
    infer_extra = add_cost(phases[1].extra, phases[2].extra)
    lines.append(
        f"{'infer_total':<16} {'':>6} "
        f"{_gflops(infer.gemm_flops):14.3f} "
        f"{_gflops(infer_extra.gemm_flops):13.3f} "
        f"{_pct(infer_extra.gemm_flops, infer.gemm_flops):8.2f}%"
    )
    action = phases[2]
    marginal = spatial_key_marginal_cost(
        layouts["infer_action"], batch=1, heads=HEADS, dim=DIM
    )
    lines.extend(
        [
            "",
            "Infer action step, one layer, batch 1:",
            (
                f"  direct attention GEMM {_gflops(action.direct.gemm_flops / action.calls):.4f} GFLOPs"
            ),
            (
                "  spatial keys alone, dense upper bound "
                f"{_gflops(marginal.gemm_flops):.4f} GFLOPs"
            ),
            (
                "  preserve-mass extra GEMM "
                f"{_gflops(action.extra.gemm_flops / max(action.calls * preserve_layers / LAYERS, 1)):.4f} GFLOPs"
            ),
            "Prefill is the same for both. Preserve-mass extra is the second action-query QK",
            "plus the spatial-current correction AV, on every active layer and denoise step.",
        ]
    )
    return "\n".join(lines)


def _benchmark(device: str, spatial_tokens: int, iters: int) -> str:
    import torch
    from torch import nn

    from fastwam.models.wan22.yrc_action_spatial_attn_middle_copy import (
        upgrade_mot_to_action_spatial_middle_copy,
    )
    from fastwam.models.wan22.yrc_mot import MoT

    layout = robotwin_mix5_layouts(spatial_tokens=spatial_tokens)["infer_action"]
    keys = layout.keys

    class _Expert(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList(nn.Identity() for _ in range(LAYERS))
            self.num_heads = HEADS
            self.attn_head_dim = DIM

    def _make(preserve: bool) -> MoT:
        mot = MoT({name: _Expert() for name in ("video", "spatial", "action")}, False)
        mot.eval()
        if preserve:
            upgrade_mot_to_action_spatial_middle_copy(
                mot,
                middle_layers=range(LAYERS),
                video_grid_hw=(12, 10),
                head_grid_hw=(8, 10),
                omega_grid_hw=(8, 10),
                copy_scale=1.0,
            )
            mot.set_as_copy_layout(
                video_len=layout.video_keys,
                spatial_curr_len=layout.spatial_current_keys,
                spatial_future_len=layout.spatial_future_keys,
                action_len=layout.action_keys,
                first_frame_len=layout.video_keys,
                latent_to_patch=None,
            )
        return mot

    torch.manual_seed(0)
    q = torch.randn(1, layout.action_queries, HEADS * DIM, device=device)
    k = torch.randn(1, keys, HEADS * DIM, device=device)
    v = torch.randn(1, keys, HEADS * DIM, device=device)
    mask = torch.ones(layout.action_queries, keys, dtype=torch.bool, device=device)
    # Action cannot read the spatial-future placeholder, matching infer_action.
    future = slice(
        layout.video_keys + layout.spatial_current_keys,
        layout.video_keys + layout.spatial_current_keys + layout.spatial_future_keys,
    )
    mask[:, future] = False

    def _time(mot: MoT) -> float:
        for _ in range(2):
            mot._mixed_attention(q, k, v, mask, layer_idx=0)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        start = torch.cuda.Event(True) if device.startswith("cuda") else None
        end = torch.cuda.Event(True) if device.startswith("cuda") else None
        if start is not None:
            start.record()
            for _ in range(iters):
                for layer in range(LAYERS):
                    mot._mixed_attention(q, k, v, mask, layer_idx=layer)
            end.record()
            torch.cuda.synchronize()
            return start.elapsed_time(end) / iters
        import time

        clock = time.perf_counter()
        for _ in range(iters):
            mot._mixed_attention(q, k, v, mask, layer_idx=0)
        return (time.perf_counter() - clock) * 1000.0 / iters

    direct_ms = _time(_make(False))
    preserve_ms = _time(_make(True))
    scope = f"{LAYERS} layers" if device.startswith("cuda") else "1 layer"
    return (
        f"\nMeasured infer-action forward on {device}, {scope}, {iters} iters:\n"
        f"  direct spatial {direct_ms:.3f} ms\n"
        f"  preserve-mass  {preserve_ms:.3f} ms\n"
        f"  wall overhead  {_pct(preserve_ms - direct_ms, direct_ms):.2f}%"
    )


def _time_full_infer(repeats: int) -> str:
    """Wall time of one real infer_action for direct spatial and preserve-mass."""
    import gc
    from pathlib import Path

    import torch
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    config_dir = str(Path(__file__).resolve().parents[1] / "configs")
    common = [
        "model.skip_dit_load_from_pretrain=true",
        "model.load_text_encoder=false",
        "model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt",
        "model.spatial_perceiver_num_latents=80",
    ]
    tasks = {
        "direct spatial": (
            "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_"
            "anticollapse_grid_pool"
        ),
        "preserve-mass": (
            "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_"
            "as_copy_grid_all_preserve_mass"
        ),
    }
    image = torch.randn(1, 3, 384, 320, device="cuda", dtype=torch.bfloat16)
    # 16px patches on 384x512 give the 24x32 Omega grid these models were trained with.
    vggt = torch.rand(1, 1, 3, 384, 512, device="cuda", dtype=torch.bfloat16)
    context = torch.zeros(1, 16, 4096, device="cuda", dtype=torch.bfloat16)
    context_mask = torch.ones(1, 16, device="cuda", dtype=torch.bool)
    proprio = torch.zeros(1, 14, device="cuda", dtype=torch.bfloat16)
    lines = ["", "Wall time of one infer_action, median of measured calls:"]
    for name, task in tasks.items():
        GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose("train", overrides=[f"task={task}", *common])
        model = instantiate(OmegaConf.to_container(cfg.model, resolve=True))
        model.eval()
        kwargs = dict(
            prompt=None,
            input_image=image,
            action_horizon=32,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            vggt_image_is_pad=vggt,
            num_inference_steps=INFER_STEPS,
            seed=0,
        )
        with torch.no_grad():
            model.infer_action(**kwargs)
        samples = []
        for _ in range(repeats):
            start, end = torch.cuda.Event(True), torch.cuda.Event(True)
            start.record()
            with torch.no_grad():
                model.infer_action(**kwargs)
            end.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(end))
        samples.sort()
        median = samples[len(samples) // 2]
        lines.append(f"  {name:<16} {median:8.1f} ms")
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--spatial-tokens", type=int, default=80)
    parser.add_argument("--preserve-layers", type=int, default=LAYERS)
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--time-infer", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    text = format_one_inference(
        batch=args.batch,
        spatial_tokens=args.spatial_tokens,
        preserve_layers=args.preserve_layers,
    )
    if args.detail:
        phases = build_report(
            batch=args.batch,
            spatial_tokens=args.spatial_tokens,
            preserve_layers=args.preserve_layers,
        )
        text += "\n\n" + format_report(
            phases,
            spatial_tokens=args.spatial_tokens,
            preserve_layers=args.preserve_layers,
        )
    if args.time_infer:
        text += _time_full_infer(args.repeats)
    print(text)


if __name__ == "__main__":
    main()
