#!/usr/bin/env python3
"""Render separate, readable action→video and action→spatial maps from real NPZ dumps.

No heatmap is inferred from a checkpoint or an existing PNG. AS-copy models use
the recorded effective copied path when present; ordinary models use native MoT
action→spatial attention. Scores are joint-softmax mass, not conditional entropy.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "as_copy_grid": "as_copy_grid_step118005_all_layers_true3cam_20261014",
    "as_copy_grid_middle": "attn_recent_completed_20261016/active_layers/as_copy_grid_middle",
    "as_copy_perceiver": "attn_recent_completed_20261016/active_layers/as_copy_perceiver",
    "as_copy_grid_all_preserve_mass": "spatial_share_20261022/as_copy_grid_all_preserve_mass",
    "video_guided_raw_omega_sidecar": "full_layer_attention_20261019/video_guided_raw_omega_sidecar",
    "vs_key_alignment": "full_layer_attention_20261020/vs_key_alignment",
    "vs_position_mask": "spatial_share_20261022/vs_position_mask",
    "vs_position_pair": "spatial_share_20261022/vs_position_pair",
    "gridpool_direct": "gridpool_direct_attention_20261022_hanging_mug",
    "video_guided_raw_omega_direct": "selected_action_attention_20261023/captures/video_guided_raw_omega_direct",
    "raw_omega_future": "selected_action_attention_20261023/captures/raw_omega_future",
    "raw_omega_future_no_vs": "selected_action_attention_20261023/captures/raw_omega_future_no_vs",
    "raw_omega_current": "selected_action_attention_20261023/captures/raw_omega_current",
    "grid_pool_future_anti": "selected_action_attention_20261023/captures/grid_pool_future_anti",
    "video_guided_raw_omega_direct_future_anti": "selected_action_attention_20261023/captures/video_guided_raw_omega_direct_future_anti",
    "conv_spatial_future": "selected_action_attention_20261023/captures/conv_spatial_future",
    "spatial_future_anti_head_rope": "selected_action_attention_20261023/captures/spatial_future_anti_head_rope",
    "spatial_future_anti_wan_init": "selected_action_attention_20261023/captures/spatial_future_anti_wan_init",
    "candidate_ema": "selected_action_attention_20261023/captures/candidate_ema",
    "multiscale_deformable_fusion": "selected_action_attention_20261023/captures/multiscale_deformable_fusion",
    "spatial_future_anti_spatial_query": "selected_action_attention_20261023/captures/spatial_future_anti_spatial_query",
}
FULL30_REPLACEMENTS = {
    "as_copy_grid_middle": "selected_action_attention_20261023/full30_captures/as_copy_grid_middle_training_layers",
    "as_copy_perceiver": "selected_action_attention_20261023/full30_captures/as_copy_perceiver",
    "video_guided_raw_omega_direct": "selected_action_attention_20261023/full30_captures/video_guided_raw_omega_direct",
    "multiscale_deformable_fusion": "selected_action_attention_20261023/captures/multiscale_deformable_fusion_full30",
}
PATTERN = re.compile(r"step(\d+)_layer(\d+)_avg\.npz$")
LEGACY_PATTERN = re.compile(r"step(\d+)_layer(\d+)_action_to_key\.npz$")


def _mass(data: np.ndarray) -> float:
    return float(np.maximum(np.asarray(data, dtype=np.float64), 0).sum())


def _select(scores: dict[int, float], limit: int = 3) -> list[int]:
    """Choose a high-mass layer from each available depth band."""
    if not scores:
        return []
    bands = ((0, 10), (10, 20), (20, 30))
    picks = [max((layer for layer in scores if lo <= layer < hi),
                 key=lambda layer: scores[layer], default=None) for lo, hi in bands]
    picks = [layer for layer in picks if layer is not None]
    for layer in sorted(scores, key=lambda layer: scores[layer], reverse=True):
        if len(picks) >= limit:
            break
        if layer not in picks:
            picks.append(layer)
    return sorted(picks)


def _heatmap(ax: plt.Axes, image: np.ndarray, values: np.ndarray) -> None:
    values = np.maximum(np.asarray(values, dtype=np.float64), 0)
    vmax = float(np.quantile(values[values > 0], 0.99)) if np.any(values > 0) else 1.0
    strength = np.clip(values / max(vmax, 1e-12), 0, 1)
    ax.imshow(image)
    ax.imshow(strength, cmap="turbo", alpha=0.7 * np.sqrt(strength),
              interpolation="nearest", extent=(0, image.shape[1], image.shape[0], 0))
    ax.set_xticks([])
    ax.set_yticks([])


def _legacy_maps(path: Path) -> tuple[np.ndarray, np.ndarray | None, str]:
    """Recover the actual effective or native action→spatial map from recorder fields."""
    with np.load(path) as z:
        video = np.asarray(z["video_first_frame_attn"], dtype=np.float64).reshape(12, 10)
        if "direct_all_raw_omega_grid" in z.files:
            routing_mass = float(np.asarray(z["effective_raw_omega_routing_mass"], dtype=np.float64).mean())
            raw_map = np.asarray(z["direct_all_raw_omega_grid"], dtype=np.float64)
            return video, raw_map * routing_mass, "direct_raw_omega_conditional_x_routing_mass"
        order = list(map(str, z["key_expert_order"]))
        lengths = list(map(int, z["key_seq_lens"]))
        if "spatial" not in order:
            return video, None, "no_spatial_recorded"
        offset = sum(lengths[:order.index("spatial")])
        length = lengths[order.index("spatial")]
        attention = np.asarray(z["action_to_key_attn"], dtype=np.float64)
        spatial = attention[:, offset:offset + length].mean(axis=0)
        if length in (80, 160):
            return video, spatial[:80].reshape(8, 10), "native_spatial_current_8x10"
        if length in (768, 1536):
            return video, spatial[:768].reshape(24, 32), "native_spatial_current_24x32"
        return video, None, f"unprojectable_spatial_{length}_tokens"


def _legacy_image(path: Path, spatial_shape: tuple[int, int] | None = None) -> np.ndarray:
    task_dir = path.parents[2]
    if spatial_shape == (24, 32):
        with Image.open(task_dir / "rgb_cam_high.png") as image:
            return np.asarray(image.convert("RGB").resize((512, 384), Image.Resampling.BILINEAR))
    with Image.open(task_dir / "rgb_stitch_robotwin.png") as image:
        mosaic = np.asarray(image.convert("RGB"))
    return mosaic if spatial_shape is None else mosaic[: mosaic.shape[0] * 2 // 3]


def _npz_spatial(z: np.lib.npyio.NpzFile) -> tuple[np.ndarray, str]:
    if "as_copy_all_projected" in z.files:
        # The projection-v2 validation map is conditional (sums to one).
        # Restore its actual recorded copied mass before comparing layers.
        copied_mass = _mass(z["as_copy_all_copied_keys"])
        return (np.asarray(z["as_copy_all_projected"], dtype=np.float64) * copied_mass,
                "as_copy_projected_x_copied_mass")
    return np.asarray(z["all_spatial_raw"], dtype=np.float64), "all_spatial_raw"


def _checkpoint(source: Path, model: str) -> str:
    candidates = [source / "summary.json", source.parent / "summary.json"]
    if "active_layers" in source.parts:
        candidates.append(source.parents[2] / model / "summary.json")
    for summary in candidates:
        if summary.is_file():
            return str(json.loads(summary.read_text(encoding="utf-8")).get("ckpt", "unknown"))
    return "unknown"


def _video(path: Path, output: Path, model: str, task: str, step: int, layer: int) -> float:
    if LEGACY_PATTERN.search(path.name):
        grid, _, _ = _legacy_maps(path)
        mosaic = _legacy_image(path)
        gh, gw = 12, 10
    else:
        with np.load(path) as z:
            grid = np.asarray(z["all_video_raw"], dtype=np.float64)
            mosaic = np.asarray(z["wan_input_rgb"], dtype=np.uint8)
            gh, gw = map(int, z["video_grid_hw"])
    if grid.shape != (gh, gw) or (gh, gw) != (12, 10):
        raise ValueError(f"Unexpected video grid {grid.shape} in {path}")
    height, width = mosaic.shape[:2]
    crops = (
        ("head", mosaic[: height * 2 // 3], grid[:8]),
        ("left wrist", mosaic[height * 2 // 3 :, : width // 2], grid[8:, :5]),
        ("right wrist", mosaic[height * 2 // 3 :, width // 2 :], grid[8:, 5:]),
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 6), layout="constrained")
    for ax, (camera, image, values) in zip(axes, crops):
        _heatmap(ax, image, values)
        ax.set_title(f"{camera} · mass={_mass(values):.3f}")
    fig.suptitle(f"{model.replace('_', ' ')} · {task}\n"
                 f"action→video · step {step}, layer {layer} · first-frame MoT attention",
                 fontsize=12)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)
    return _mass(grid)


def _spatial(path: Path, output: Path, model: str, task: str,
             step: int, layer: int) -> tuple[float, str]:
    if LEGACY_PATTERN.search(path.name):
        _, values, field = _legacy_maps(path)
        if values is None:
            raise ValueError(f"No projectable spatial attention in {path}")
        image = _legacy_image(path, values.shape)
        grid_hw = values.shape
        effective = field == "direct_raw_omega_conditional_x_routing_mass"
    else:
        with np.load(path) as z:
            values, field = _npz_spatial(z)
            effective = field == "as_copy_projected_x_copied_mass"
            image = np.asarray(z["vggt_effective_rgb"], dtype=np.uint8)
            patch_grid = tuple(map(int, z["vggt_patch_grid_hw"]))
            if effective and values.shape != patch_grid:
                mosaic = np.asarray(z["wan_input_rgb"], dtype=np.uint8)
                image = mosaic[: mosaic.shape[0] * 2 // 3]
                grid_hw = (8, 10)
            else:
                grid_hw = patch_grid
    if values.shape != grid_hw:
        raise ValueError(f"Spatial grid {values.shape} != {grid_hw} in {path}")
    fig, ax = plt.subplots(figsize=(9, 7), layout="constrained")
    _heatmap(ax, image, values)
    label = ("effective copied A→S" if field == "as_copy_projected_x_copied_mass" else
             "effective direct A→raw-Ω" if effective else "native MoT A→S")
    mass_label = "routing mass (overlaps video)" if effective else "joint/copy mass"
    ax.set_title(f"{model.replace('_', ' ')} · {task}\n{label} · step {step}, layer {layer}\n"
                 f"{mass_label}={_mass(values):.4f} · {field}", fontsize=11)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)
    return _mass(values), field


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=ROOT / "diag_out")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "diag_out" / "selected_action_attention_20261023")
    parser.add_argument("--step", type=int, default=9)
    parser.add_argument("--task", default="hanging_mug")
    parser.add_argument("--sources-json", type=Path, default=None,
                        help="JSON object mapping model labels to source directories relative to --source-root.")
    args = parser.parse_args()
    sources = json.loads(args.sources_json.read_text(encoding="utf-8")) if args.sources_json else SOURCES
    args.output.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    for model, spec in sources.items():
        relative = spec["source"] if isinstance(spec, dict) else spec
        model_task = spec.get("task", args.task) if isinstance(spec, dict) else args.task
        replacement = FULL30_REPLACEMENTS.get(model) if args.sources_json is None else None
        if replacement and (args.source_root / replacement / "summary.json").is_file():
            relative = replacement
        source = args.source_root / relative / model_task
        files: dict[int, Path] = {}
        for path in source.glob("**/projection_v2/numeric/*_avg.npz"):
            match = PATTERN.search(path.name)
            if match and int(match.group(1)) == args.step:
                files[int(match.group(2))] = path
        if not files:
            for path in source.glob("**/numeric/*_action_to_key.npz"):
                match = LEGACY_PATTERN.search(path.name)
                if match and int(match.group(1)) == args.step:
                    files[int(match.group(2))] = path
        if not files:
            manifest.append({"model": model, "status": "missing_numeric", "source": str(source),
                             "checkpoint": _checkpoint(source, model)})
            continue
        video_scores, spatial_scores, copied_scores = {}, {}, {}
        for layer, path in files.items():
            if LEGACY_PATTERN.search(path.name):
                video_map, spatial_map, _ = _legacy_maps(path)
                video_scores[layer] = _mass(video_map)
                if spatial_map is not None:
                    spatial_scores[layer] = _mass(spatial_map)
            else:
                with np.load(path) as z:
                    video_scores[layer] = _mass(z["all_video_raw"])
                    key_order = list(map(str, z["key_order"])) if "key_order" in z.files else []
                    has_spatial = "spatial" in key_order or "as_copy_all_projected" in z.files
                    if has_spatial:
                        spatial_map, _ = _npz_spatial(z)
                        spatial_scores[layer] = _mass(spatial_map)
                    if "as_copy_all_copied_keys" in z.files:
                        copied_scores[layer] = _mass(z["as_copy_all_copied_keys"])
        video_layers = _select(video_scores)
        spatial_layers = _select(spatial_scores)
        if copied_scores and not any(layer in copied_scores for layer in spatial_layers):
            spatial_layers = sorted([*spatial_layers, max(copied_scores, key=copied_scores.get)])
        model_dir = args.output / model
        model_dir.mkdir(exist_ok=True)
        figures = []
        for modality, layers in (("video", video_layers), ("spatial", spatial_layers)):
            for layer in layers:
                output = model_dir / f"{model_task}_step{args.step:02d}_layer{layer:02d}_{modality}.png"
                if modality == "video":
                    mass = _video(files[layer], output, model, model_task, args.step, layer)
                    field = "all_video_raw"
                else:
                    mass, field = _spatial(files[layer], output, model, model_task,
                                           args.step, layer)
                figures.append({"modality": modality, "layer": layer, "mass": mass,
                                "field": field, "image": str(output.relative_to(args.output)),
                                "source": str(files[layer])})
        status = ("video_only" if len(files) >= 3 and not spatial_layers else
                  "rendered" if len(files) >= 3 else "partial_layers")
        manifest.append({"model": model, "task": model_task, "status": status, "available_layers": sorted(files),
                         "checkpoint": _checkpoint(source, model),
                         "video_layers": video_layers, "spatial_layers": spatial_layers,
                         "figures": figures})
        print(f"{model}: {len(files)} source layers, video={video_layers}, spatial={spatial_layers}")
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.output / "figures.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, ["model", "modality", "layer", "mass", "field", "image", "source"])
        writer.writeheader()
        for item in manifest:
            for figure in item.get("figures", []):
                writer.writerow({"model": item["model"], **figure})
    lines = [
        "# AS-copy 以来：分层 action attention 投影",
        "",
        f"观测：各模型记录于 manifest 的任务演示 episode 0 中间帧，head/left/right 三路相机，"
        f"同一 denoise step {args.step}。"
        "各模型来自各自 checkpoint 的已有真实 attention NPZ；这不是闭环成功/失败轨迹。",
        "",
        "层选择：对 video 和 spatial **分别**按 joint-softmax mass，在早期"
        " 0–9、中期 10–19、后期 20–29 各选最高层；只有选层数据时从可用层中选。"
        "若这三个 spatial 层都避开了 AS-copy 的实际生效层，额外补一个"
        "复制质量最高的生效层。"
        "每层、每模态保存独立 PNG，不再将 30 层缩成一张图。",
        "",
        "AS-copy 的 spatial 图优先使用记录的 `as_copy_all_projected`"
        "（条件图）乘以 `as_copy_all_copied_keys` 的质量；"
        "Direct 模型使用 `direct_all_raw_omega_grid`"
        " 乘以记录的 routing mass（实际 sidecar 路径）；其他模型使用原生 MoT A→S。"
        "前者若为 8×10，投影到 Wan head；24×32 则投影到 VGGT 有效画面。"
        "8×10 网格叠加用于定位 token，不表示 Wan patch 与 Ω pooling 的真实感受野逐像素一致。"
        "Legacy recorder 的 24×32 spatial 使用原始 head 相机等比缩放做背景，"
        "可能与 VGGT 预处理有像素级偏差，不能作为精确像素对齐证据。"
        "AS-copy 和 Direct 的有效 spatial routing mass 都与 head-video 共享来源，"
        "不可和 video mass 相加；attention mass 也不等于 value/gate 后的贡献范数。"
        "不同相机的 video 热图各自调色，颜色深浅不可跨相机比较，标题中的"
        " `mass` 才是可比的绝对占比。",
        "`video_only` 表示该模型的注意力 key 中没有 spatial；只输出真实存在的"
        " action→video 图，不用全零热图冒充 action→spatial。",
        "",
        "**grid-middle 配置校正：**step 118005 checkpoint 保存的训练配置"
        " `as_copy_middle_layers=[6,7,8,9,10,11,12,13,14,15]`，"
        "而当前 task YAML 只列五层。本报告优先使用显式覆盖训练设置的"
        " full30 capture；旧五层图仅作历史记录，不用于这里的最终选层。",
        "",
        "| 模型 | 演示任务 | checkpoint | 状态 | 可用层数 | video 选层 | spatial 选层 |",
        "|---|---|---|---|---:|---|---|",
    ]
    for item in manifest:
        lines.append("| {model} | {task} | {checkpoint} | {status} | {count} | {video} | {spatial} |".format(
            model=item["model"], task=item.get("task", args.task),
            checkpoint=Path(item["checkpoint"]).name if item["checkpoint"] != "unknown" else "unknown",
            status=item["status"],
            count=len(item.get("available_layers", [])),
            video=", ".join(map(str, item.get("video_layers", []))) or "—",
            spatial=", ".join(map(str, item.get("spatial_layers", []))) or "—",
        ))
    lines.extend(["", "## 独立图片", ""])
    for item in manifest:
        if not item.get("figures"):
            continue
        lines.append(f"### {item['model']}")
        lines.append("")
        for figure in item["figures"]:
            lines.append(
                f"- {figure['modality']} layer {figure['layer']:02d}, "
                f"mass={figure['mass']:.4f}："
                f"[{Path(figure['image']).name}]({figure['image']})"
            )
        lines.append("")
    (args.output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Manifest: {args.output / 'manifest.json'}")


if __name__ == "__main__":
    main()
