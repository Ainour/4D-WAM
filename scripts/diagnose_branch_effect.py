#!/usr/bin/env python3
"""Measure local and end-to-end effects of an optional spatial mechanism.

For one held-out RoboTwin observation this script runs deterministic action
inference twice: once with the checkpoint unchanged and once with only the
selected spatial/fusion mechanism disabled. It also records each mechanism's
local correction RMS relative to the receiver's base attention output RMS.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.diag_trained_anticollapse_attn import (  # noqa: E402
    DEFAULT_CACHE,
    DEFAULT_DATA_ROOT,
    _proprio,
    _read_rgb_frame,
    _robotwin_stitch,
    load_model,
)
from scripts.load_text_embed_cache import (  # noqa: E402
    load_task_from_dataset,
    load_text_embed_cache,
)
from fastwam.models.wan22.yrc_branch_effect_diagnostics import (  # noqa: E402
    clear_branch_effect_records,
    stop_branch_effect_capture,
)


def _tensor_action(output: Any) -> np.ndarray:
    if not isinstance(output, dict) or "action" not in output:
        raise ValueError("infer_action output does not contain an `action` tensor")
    action = output["action"]
    if isinstance(action, torch.Tensor):
        action = action.detach().float().cpu().numpy()
    return np.asarray(action, dtype=np.float64)


def _parameter_dict_snapshot(parameters: Any) -> dict[str, torch.Tensor]:
    return {name: value.detach().clone() for name, value in parameters.items()}


@contextlib.contextmanager
def disabled_spatial_mechanism(model: Any) -> Iterator[str]:
    """Temporarily disable exactly one recognized experimental mechanism."""
    mot = model.mot
    if hasattr(mot, "video_guided_raw_omega"):
        parameters = mot.video_guided_raw_omega.layer_gate
        saved = _parameter_dict_snapshot(parameters)
        with torch.no_grad():
            for value in parameters.values():
                value.zero_()
        try:
            yield "video_guided_raw_omega_gate_zero"
        finally:
            with torch.no_grad():
                for name, value in parameters.items():
                    value.copy_(saved[name])
        return
    if hasattr(mot, "vska_layer_gate"):
        parameters = mot.vska_layer_gate
        saved = _parameter_dict_snapshot(parameters)
        with torch.no_grad():
            for value in parameters.values():
                value.zero_()
        try:
            yield "vs_key_alignment_gate_zero"
        finally:
            with torch.no_grad():
                for name, value in parameters.items():
                    value.copy_(saved[name])
        return
    if hasattr(mot, "vsp_mode"):
        if mot.vsp_mode == "pair":
            parameters = mot.vsp_gates
            saved = _parameter_dict_snapshot(parameters)
            with torch.no_grad():
                for value in parameters.values():
                    value.zero_()
            try:
                yield "vs_position_pair_gate_zero"
            finally:
                with torch.no_grad():
                    for name, value in parameters.items():
                        value.copy_(saved[name])
            return
        saved_layers = mot.vsp_layers
        mot.vsp_layers = frozenset()
        try:
            yield "vs_position_mask_closed"
        finally:
            mot.vsp_layers = saved_layers
        return
    if hasattr(mot, "as_copy_scale"):
        saved_scale = float(mot.as_copy_scale)
        mot.as_copy_scale = 0.0
        try:
            yield "as_copy_scale_zero"
        finally:
            mot.as_copy_scale = saved_scale
        return
    raise ValueError(
        f"Unsupported model mechanism on {type(mot).__name__}; refusing to "
        "silently compare identical models."
    )


def _prepare_observation(
    *,
    model: Any,
    processor: Any,
    task: str,
    episode: int,
    frame_index: int,
    data_root: Path,
    cache_dir: Path,
) -> dict[str, torch.Tensor]:
    dataset = data_root / task
    video_root = dataset / "videos" / "chunk-000"
    paths = [
        video_root / camera / f"episode_{episode:06d}.mp4"
        for camera in (
            "observation.images.cam_high",
            "observation.images.cam_left_wrist",
            "observation.images.cam_right_wrist",
        )
    ]
    views = [_read_rgb_frame(path, frame_index) for path in paths]
    stitch = _robotwin_stitch(*views)
    image = torch.from_numpy(stitch).permute(2, 0, 1).unsqueeze(0)
    image = image.to(device=model.device, dtype=model.torch_dtype)
    image = image * (2.0 / 255.0) - 1.0

    cameras = torch.stack(
        [torch.from_numpy(view).permute(2, 0, 1).contiguous() for view in views]
    )
    vggt = processor.load_and_preprocess_images(cameras)
    if not isinstance(vggt, torch.Tensor):
        vggt = torch.stack(list(vggt), dim=0)
    vggt = vggt.to(device=model.device, dtype=model.torch_dtype)

    instruction = load_task_from_dataset(0, dataset)
    embedding = load_text_embed_cache(task=instruction, cache_dir=cache_dir)
    context = embedding["context"].clone()
    mask = embedding["mask"].clone()
    context[~mask] = 0.0
    # Match the project's Wan2.2 dataset convention.
    mask = torch.ones_like(mask)
    return {
        "context": context.unsqueeze(0).to(
            device=model.device, dtype=model.torch_dtype
        ),
        "context_mask": mask.unsqueeze(0).to(
            device=model.device, dtype=torch.bool
        ),
        "input_image": image,
        "vggt_image_is_pad": vggt,
    }


def _run_action(
    model: Any,
    observation: dict[str, torch.Tensor],
    *,
    proprio: torch.Tensor,
    horizon: int,
    inference_steps: int,
    seed: int,
) -> np.ndarray:
    with torch.no_grad():
        output = model.infer_action(
            prompt=None,
            **observation,
            action_horizon=int(horizon),
            proprio=proprio,
            num_inference_steps=int(inference_steps),
            seed=int(seed),
            rand_device="cpu",
            tiled=False,
            enable_attn_vis=False,
        )
    return _tensor_action(output)


def _aggregate_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        key = (
            record["mechanism"],
            record["layer_idx"],
            record["receiver"],
            record["query_mode"],
        )
        groups[key].append(record)
    rows = []
    metric_names = (
        "base_rms",
        "correction_rms",
        "correction_to_base_rms",
        "post_rms",
        "base_correction_cosine",
    )
    for key, values in sorted(groups.items()):
        row = {
            "mechanism": key[0],
            "layer_idx": key[1],
            "receiver": key[2],
            "query_mode": key[3],
            "calls": len(values),
        }
        for name in metric_names:
            array = np.asarray([value[name] for value in values], dtype=np.float64)
            row[f"{name}_mean"] = float(array.mean())
            row[f"{name}_min"] = float(array.min())
            row[f"{name}_max"] = float(array.max())
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--task-cfg", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--task", default="hanging_mug")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frame-index", type=int, default=-1)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--latents", type=int, default=128)
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, processor, cfg = load_model(
        args.ckpt, args.stats, args.task_cfg, args.latents, args.device
    )
    observation = _prepare_observation(
        model=model,
        processor=processor,
        task=args.task,
        episode=args.episode,
        frame_index=args.frame_index,
        data_root=args.data_root,
        cache_dir=args.cache_dir,
    )
    horizon = cfg.EVALUATION.action_horizon or 32
    proprio = _proprio(model, processor)

    clear_branch_effect_records(model.mot)
    baseline = _run_action(
        model,
        observation,
        proprio=proprio,
        horizon=horizon,
        inference_steps=args.num_inference_steps,
        seed=args.seed,
    )
    records = list(getattr(model.mot, "_branch_effect_records", []))
    stop_branch_effect_capture(model.mot)

    with disabled_spatial_mechanism(model) as intervention:
        disabled = _run_action(
            model,
            observation,
            proprio=proprio,
            horizon=horizon,
            inference_steps=args.num_inference_steps,
            seed=args.seed,
        )

    if baseline.shape != disabled.shape:
        raise ValueError(
            f"Action shape changed: baseline={baseline.shape}, disabled={disabled.shape}"
        )
    delta = baseline - disabled
    baseline_rms = float(np.sqrt(np.mean(np.square(baseline))))
    action_rmse = float(np.sqrt(np.mean(np.square(delta))))
    flat_a = baseline.reshape(-1)
    flat_b = disabled.reshape(-1)
    cosine = float(
        np.dot(flat_a, flat_b)
        / max(np.linalg.norm(flat_a) * np.linalg.norm(flat_b), 1e-12)
    )
    summary = {
        "label": args.label,
        "checkpoint": str(args.ckpt),
        "task_config": args.task_cfg,
        "task": args.task,
        "episode": args.episode,
        "frame_index": args.frame_index,
        "seed": args.seed,
        "num_inference_steps": args.num_inference_steps,
        "intervention": intervention,
        "action_shape": list(baseline.shape),
        "baseline_action_rms": baseline_rms,
        "disabled_action_rms": float(np.sqrt(np.mean(np.square(disabled)))),
        "action_rmse": action_rmse,
        "normalized_action_rmse": action_rmse / max(baseline_rms, 1e-12),
        "action_max_abs_delta": float(np.max(np.abs(delta))),
        "action_cosine_similarity": cosine,
        "local_record_count": len(records),
    }
    rows = _aggregate_records(records)
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.out_dir / "local_records.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (args.out_dir / "local_effect_by_layer.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(rows[0]) if rows else ["mechanism"]
        )
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(
        args.out_dir / "paired_actions.npz",
        baseline=baseline,
        mechanism_disabled=disabled,
        delta=delta,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
