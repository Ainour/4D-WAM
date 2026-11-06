"""Geometry-aware attention projection for RoboTwin three-camera inference.

This module keeps probability computation separate from display contrast.  The
saved ``.npz`` files therefore remain suitable for quantitative analysis while
the PNGs use robust contrast and mass contours for readability.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch

from .yrc_mot_attn_vis import extract_action_to_key_attn


@dataclass(frozen=True)
class RoboTwinMosaicGeometry:
    """Explicit policy layout: head above left/right wrist cameras."""

    image_hw: Tuple[int, int]
    grid_hw: Tuple[int, int]
    head_height_px: int
    wrist_split_x_px: int
    head_rows: int
    wrist_split_col: int

    @classmethod
    def build(
        cls, image_hw: Tuple[int, int], grid_hw: Tuple[int, int]
    ) -> "RoboTwinMosaicGeometry":
        ih, iw = (int(x) for x in image_hw)
        gh, gw = (int(x) for x in grid_hw)
        if ih <= 0 or iw <= 0 or gh <= 0 or gw <= 0:
            raise ValueError(f"Invalid image/grid geometry: {image_hw}, {grid_hw}")

        # deploy_policy.py constructs 320x384 as head 320x256 followed by two
        # 160x128 wrists. Preserve these exact ratios for resized equivalents.
        if (2 * ih) % 3 or iw % 2:
            raise ValueError(
                f"RoboTwin mosaic must have 2/3-height head and two equal wrists; got {ih}x{iw}."
            )
        head_px = 2 * ih // 3
        split_px = iw // 2
        if (head_px * gh) % ih or (split_px * gw) % iw:
            raise ValueError(
                "Camera boundaries do not align with the Wan token grid: "
                f"image={image_hw}, grid={grid_hw}."
            )
        return cls(
            image_hw=(ih, iw),
            grid_hw=(gh, gw),
            head_height_px=head_px,
            wrist_split_x_px=split_px,
            head_rows=head_px * gh // ih,
            wrist_split_col=split_px * gw // iw,
        )

    def pixel_slices(self) -> Dict[str, Tuple[slice, slice]]:
        ih, iw = self.image_hw
        return {
            "head": (slice(0, self.head_height_px), slice(0, iw)),
            "left_wrist": (slice(self.head_height_px, ih), slice(0, self.wrist_split_x_px)),
            "right_wrist": (slice(self.head_height_px, ih), slice(self.wrist_split_x_px, iw)),
        }

    def grid_slices(self) -> Dict[str, Tuple[slice, slice]]:
        gh, gw = self.grid_hw
        return {
            "head": (slice(0, self.head_rows), slice(0, gw)),
            "left_wrist": (slice(self.head_rows, gh), slice(0, self.wrist_split_col)),
            "right_wrist": (slice(self.head_rows, gh), slice(self.wrist_split_col, gw)),
        }


def _to_uint8_image(image: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
    if isinstance(image, torch.Tensor):
        x = image.detach().float().cpu().numpy()
    else:
        x = np.asarray(image)
    while x.ndim > 3:
        x = x[0]
    if x.ndim != 3:
        raise ValueError(f"Expected CHW/HWC image, got {x.shape}")
    if x.shape[0] in (1, 3):
        x = np.moveaxis(x, 0, -1)
    x = x.astype(np.float32)
    if x.max() > 1.5:
        x = x / 255.0
    elif x.min() < -0.01:
        x = (x + 1.0) * 0.5
    if x.shape[-1] == 1:
        x = np.repeat(x, 3, axis=-1)
    return (np.clip(x, 0.0, 1.0) * 255.0).astype(np.uint8)


def _as_matrix(x: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().float().cpu().numpy()
    out = np.asarray(x, dtype=np.float32)
    if out.ndim == 3 and out.shape[0] == 1:
        out = out[0]
    if out.ndim != 2:
        raise ValueError(f"Expected [M,N] latent-to-patch attention, got {out.shape}")
    return out


def _action_groups(n: int) -> Dict[str, np.ndarray]:
    indices = np.arange(n, dtype=np.int64)
    chunks = np.array_split(indices, 3)
    groups = {"all": indices}
    for name, chunk in zip(("early", "middle", "late"), chunks):
        if chunk.size:
            groups[name] = chunk
    return groups


def _conditional(raw: np.ndarray) -> np.ndarray:
    raw = np.maximum(np.asarray(raw, dtype=np.float64), 0.0)
    total = float(raw.sum())
    return (raw / total).astype(np.float32) if total > 0 else np.zeros_like(raw, dtype=np.float32)


def _map_stats(raw: np.ndarray) -> Dict[str, float]:
    p = _conditional(raw)
    flat = p.ravel()
    if not flat.size or float(flat.sum()) <= 0:
        return {"mass": float(np.asarray(raw).sum()), "entropy_norm": 0.0, "peak": 0.0,
                "support80_fraction": 0.0,
                "centroid_x": float("nan"), "centroid_y": float("nan")}
    h, w = p.shape
    yy, xx = np.mgrid[0:h, 0:w]
    entropy = -float(np.sum(flat * np.log(flat + 1e-12)))
    ranked = np.sort(flat)[::-1]
    support80 = int(np.searchsorted(np.cumsum(ranked), 0.8, side="left")) + 1
    return {
        "mass": float(np.asarray(raw).sum()),
        "entropy_norm": entropy / max(float(np.log(flat.size)), 1e-12),
        "peak": float(flat.max()),
        "support80_fraction": float(support80 / flat.size),
        "centroid_x": float(np.sum(p * ((xx + 0.5) / w))),
        "centroid_y": float(np.sum(p * ((yy + 0.5) / h))),
    }


def _resize_probability(p: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    tensor = torch.from_numpy(_conditional(p))[None, None]
    resized = torch.nn.functional.interpolate(
        tensor, size=target_hw, mode="bilinear", align_corners=False
    )[0, 0].numpy()
    return _conditional(resized)


def _agreement(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    pa = _conditional(a).ravel().astype(np.float64)
    pb = _conditional(b).ravel().astype(np.float64)
    m = 0.5 * (pa + pb)
    js = 0.5 * np.sum(pa * np.log((pa + 1e-12) / (m + 1e-12)))
    js += 0.5 * np.sum(pb * np.log((pb + 1e-12) / (m + 1e-12)))
    cosine = float(np.dot(pa, pb) / (np.linalg.norm(pa) * np.linalg.norm(pb) + 1e-12))
    return {"js_divergence": float(js), "cosine_similarity": cosine}


def _contrast(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float32)
    positive = p[p > 0]
    if not positive.size:
        return np.zeros_like(p)
    lo, hi = np.percentile(positive, [5.0, 99.0])
    if hi <= lo:
        return (p > 0).astype(np.float32)
    return np.clip((p - lo) / (hi - lo), 0.0, 1.0)


def _mass_mask(p: np.ndarray, retained: float = 0.8) -> np.ndarray:
    flat = _conditional(p).ravel()
    order = np.argsort(flat)[::-1]
    keep = np.zeros_like(flat, dtype=bool)
    if order.size:
        count = int(np.searchsorted(np.cumsum(flat[order]), retained, side="left")) + 1
        keep[order[:count]] = True
    return keep.reshape(np.asarray(p).shape)


def _overlay(image: np.ndarray, probability: np.ndarray, alpha: float = 0.62) -> np.ndarray:
    import matplotlib.cm as cm
    from PIL import Image

    h, w = image.shape[:2]
    c = _contrast(probability)
    heat = np.asarray(
        Image.fromarray((c * 255).astype(np.uint8)).resize((w, h), resample=Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    color = cm.turbo(heat)[..., :3]
    base = image.astype(np.float32) / 255.0
    weight = alpha * np.sqrt(heat)[..., None]
    return (np.clip(base * (1.0 - weight) + color * weight, 0.0, 1.0) * 255).astype(np.uint8)


def _plot_overlay(ax, image: np.ndarray, probability: np.ndarray) -> None:
    """Render robust color and a contour only for genuinely compact support."""
    from PIL import Image

    ax.imshow(_overlay(image, probability))
    mask = _mass_mask(probability, retained=0.8).astype(np.uint8)
    # A high-entropy map needs most cells to retain 80% mass. Drawing all of
    # their cell boundaries creates a misleading maze, so omit the contour.
    if float(mask.mean()) > 0.35:
        return
    mask_px = np.asarray(
        Image.fromarray(mask).resize(
            (image.shape[1], image.shape[0]), resample=Image.Resampling.NEAREST
        )
    )
    if mask_px.min() != mask_px.max():
        ax.contour(mask_px, levels=[0.5], colors="white", linewidths=1.0)


def build_projection_v2(
    attn_info: Dict[str, Any],
    input_image: Union[torch.Tensor, np.ndarray],
    vggt_image: Union[torch.Tensor, np.ndarray],
    video_grid_hw: Tuple[int, int],
    video_tokens_per_frame: int,
    spatial_latent_to_patch_attn: Union[torch.Tensor, np.ndarray],
    spatial_patch_size: int = 16,
    head_idx: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute exact raw/conditional maps without any rendering side effects."""
    action_attn, key_slices, key_order, key_lens = extract_action_to_key_attn(
        attn_info, head_idx=head_idx
    )
    if "video" not in key_slices or "spatial" not in key_slices:
        raise ValueError(f"Projection v2 requires video and spatial keys, got {key_order}")

    mosaic = _to_uint8_image(input_image)
    head_image = _to_uint8_image(vggt_image)
    geometry = RoboTwinMosaicGeometry.build(mosaic.shape[:2], video_grid_hw)
    gh, gw = geometry.grid_hw
    tpf = int(video_tokens_per_frame)
    if tpf != gh * gw:
        raise ValueError(f"video_tokens_per_frame={tpf} does not match explicit grid {gh}x{gw}")

    l2p = _as_matrix(spatial_latent_to_patch_attn)
    spatial_len = key_slices["spatial"].stop - key_slices["spatial"].start
    if l2p.shape[0] != spatial_len:
        raise ValueError(f"Spatial keys={spatial_len} but latent-to-patch rows={l2p.shape[0]}")
    hh, hw = head_image.shape[:2]
    patch = int(spatial_patch_size)
    if patch <= 0:
        raise ValueError(f"spatial_patch_size must be positive, got {patch}")
    patch_grid = (hh // patch, hw // patch)
    if patch_grid[0] * patch_grid[1] != l2p.shape[1]:
        raise ValueError(
            "VGGT patch geometry is not exact: "
            f"image={hh}x{hw}, patch={patch}, floor-grid={patch_grid}, tokens={l2p.shape[1]}."
        )
    # Omega's Conv2d patch embedding uses kernel=stride=patch_size. If H/W are
    # not divisible, its grid covers the top-left floor(H/p)*p × floor(W/p)*p
    # pixels; the bottom/right remainder is not represented by any token.
    effective_hw = (patch_grid[0] * patch, patch_grid[1] * patch)
    head_effective_image = head_image[: effective_hw[0], : effective_hw[1]]

    video = action_attn[:, key_slices["video"]]
    spatial = action_attn[:, key_slices["spatial"]]
    groups: Dict[str, Dict[str, np.ndarray]] = {}
    metrics: Dict[str, Any] = {}
    head_grid_slice = geometry.grid_slices()["head"]
    for name, ids in _action_groups(action_attn.shape[0]).items():
        video_raw = video[ids].mean(axis=0)[:tpf].reshape(gh, gw)
        spatial_raw = (spatial[ids].mean(axis=0) @ l2p).reshape(patch_grid)
        video_head = video_raw[head_grid_slice]
        spatial_on_video_head = _resize_probability(spatial_raw, video_head.shape)
        groups[name] = {
            "video_raw": video_raw.astype(np.float32),
            "video_conditional": _conditional(video_raw),
            "spatial_raw": spatial_raw.astype(np.float32),
            "spatial_conditional": _conditional(spatial_raw),
        }
        region_mass = {
            region: float(video_raw[sl].sum()) for region, sl in geometry.grid_slices().items()
        }
        metrics[name] = {
            "action_indices": [int(ids[0]), int(ids[-1]) + 1],
            "video": _map_stats(video_raw),
            "video_region_mass": region_mass,
            "spatial_projected": _map_stats(spatial_raw),
            "head_cross_path_agreement": _agreement(_conditional(video_head), spatial_on_video_head),
        }

    return {
        "action_to_key": action_attn.astype(np.float32),
        "key_order": key_order,
        "key_lens": key_lens,
        "mosaic": mosaic,
        "head_image": head_image,
        "head_effective_image": head_effective_image,
        "geometry": geometry,
        "patch_grid_hw": patch_grid,
        "spatial_patch_size": patch,
        "spatial_effective_hw": effective_hw,
        "groups": groups,
        "metrics": metrics,
    }


def _build_as_copy_validation(
    attn_info: Dict[str, Any],
    *,
    latent_to_patch: np.ndarray,
    patch_grid_hw: Tuple[int, int],
    head_grid_hw: Tuple[int, int],
    head_idx: Optional[int],
) -> Optional[Dict[str, Any]]:
    """Build directly comparable maps for the isolated AS-copy variants."""
    if "as_copy_attn_video_head" not in attn_info or "as_copy_attn_spatial" not in attn_info:
        return None

    def select(value: Any) -> np.ndarray:
        if isinstance(value, torch.Tensor):
            value = value.detach().float().cpu().numpy()
        array = np.asarray(value, dtype=np.float32)
        if array.ndim != 4:
            raise ValueError(f"AS-copy attention must be [B,H,A,K], got {array.shape}")
        array = array[0]
        return array.mean(axis=0) if head_idx is None else array[int(head_idx)]

    video_head = select(attn_info["as_copy_attn_video_head"])
    spatial = select(attn_info["as_copy_attn_spatial"])
    mode = str(attn_info.get("as_copy_mode", "unknown"))
    head_tokens = int(head_grid_hw[0] * head_grid_hw[1])
    if video_head.shape[-1] != head_tokens:
        raise ValueError(
            f"Recorded head attention has {video_head.shape[-1]} tokens, expected {head_tokens}."
        )

    groups: Dict[str, Dict[str, Any]] = {}
    for name, ids in _action_groups(video_head.shape[0]).items():
        source = video_head[ids].mean(axis=0).reshape(head_grid_hw)
        copied_keys = spatial[ids].mean(axis=0)
        if mode == "grid":
            if copied_keys.size != head_tokens:
                raise ValueError(
                    f"Grid-copy spatial width={copied_keys.size}, expected {head_tokens}."
                )
            projected = copied_keys.reshape(head_grid_hw)
            source_aligned = source
        elif mode == "perceiver":
            if latent_to_patch.shape[0] < copied_keys.size:
                raise ValueError(
                    "L2P has fewer latent rows than copied spatial weights: "
                    f"{latent_to_patch.shape[0]} < {copied_keys.size}."
                )
            projected = (copied_keys @ latent_to_patch[: copied_keys.size]).reshape(
                patch_grid_hw
            )
            source_aligned = _resize_probability(source, patch_grid_hw)
        else:
            raise ValueError(f"Unknown recorded as_copy_mode={mode!r}")

        source_cond = _conditional(source_aligned)
        projected_cond = _conditional(projected)
        difference = np.abs(source_cond - projected_cond).astype(np.float32)
        groups[name] = {
            "source": source_cond,
            "projected": projected_cond,
            "difference": difference,
            "copied_keys": copied_keys.astype(np.float32),
            "source_mass": float(source.sum()),
            "copied_mass": float(copied_keys.sum()),
            "mass_abs_error": float(abs(source.sum() - copied_keys.sum())),
            "max_abs_error": float(difference.max()),
            "mean_abs_error": float(difference.mean()),
            "agreement": _agreement(source_cond, projected_cond),
        }
    return {"mode": mode, "groups": groups}


def save_attention_projection_v2(
    *,
    attn_info: Dict[str, Any],
    save_dir: str,
    step_idx: int,
    layer_idx: int,
    input_image: Union[torch.Tensor, np.ndarray],
    vggt_image: Union[torch.Tensor, np.ndarray],
    video_grid_hw: Tuple[int, int],
    video_tokens_per_frame: int,
    spatial_latent_to_patch_attn: Union[torch.Tensor, np.ndarray],
    spatial_patch_size: int = 16,
    tag: str = "",
    head_idx: Optional[int] = None,
    skip_image: bool = False,
) -> Dict[str, Any]:
    result = build_projection_v2(
        attn_info, input_image, vggt_image, video_grid_hw, video_tokens_per_frame,
        spatial_latent_to_patch_attn, spatial_patch_size=spatial_patch_size, head_idx=head_idx,
    )
    head_suffix = "avg" if head_idx is None else f"head{int(head_idx):02d}"
    prefix = f"step{step_idx:02d}_layer{layer_idx:02d}_{head_suffix}"
    if tag:
        prefix = f"{tag}_{prefix}"
    numeric_dir = os.path.join(save_dir, "projection_v2", "numeric")
    image_dir = os.path.join(save_dir, "projection_v2", "image")
    os.makedirs(numeric_dir, exist_ok=True)

    payload: Dict[str, Any] = {
        "action_to_key": result["action_to_key"],
        # Preserve the actual last-layer Perceiver cross-attention. This is
        # [num_latents, num_patches] (typically 128 x 768), unlike the
        # projected action→patch maps below.
        "latent_to_patch_attn": _as_matrix(spatial_latent_to_patch_attn).astype(np.float32),
        "wan_input_rgb": result["mosaic"],
        "vggt_effective_rgb": result["head_effective_image"],
        "key_order": np.asarray(result["key_order"]),
        "key_lens": np.asarray(result["key_lens"], dtype=np.int32),
        "video_grid_hw": np.asarray(video_grid_hw, dtype=np.int32),
        "vggt_patch_grid_hw": np.asarray(result["patch_grid_hw"], dtype=np.int32),
        "vggt_patch_size": np.int32(result["spatial_patch_size"]),
        "vggt_effective_hw": np.asarray(result["spatial_effective_hw"], dtype=np.int32),
    }
    if "head_moe_gains" in attn_info:
        from .yrc_head_moe_diagnostics import head_moe_numeric_payload

        payload.update(head_moe_numeric_payload(attn_info))
    if "vs_moe_mode" in attn_info:
        from .yrc_video_spatial_moe_diagnostics import video_spatial_moe_payload

        payload.update(video_spatial_moe_payload(attn_info))
    # Preserve method-specific key-alignment diagnostics alongside the common
    # action→modality projection. This lets analysis inspect what the variant
    # actually added instead of inferring it from ordinary attention maps.
    for name, value in attn_info.items():
        if not str(name).startswith("vska_") or value is None:
            continue
        if torch.is_tensor(value):
            value = value.detach().float().cpu().numpy()
        payload[str(name)] = np.asarray(value)
    for group, maps in result["groups"].items():
        for name, value in maps.items():
            payload[f"{group}_{name}"] = value

    copy_validation = _build_as_copy_validation(
        attn_info,
        latent_to_patch=_as_matrix(spatial_latent_to_patch_attn),
        patch_grid_hw=result["patch_grid_hw"],
        head_grid_hw=(result["geometry"].head_rows, result["geometry"].grid_hw[1]),
        head_idx=head_idx,
    )
    if copy_validation is not None:
        payload["as_copy_mode"] = np.asarray(copy_validation["mode"])
        for group, values in copy_validation["groups"].items():
            for name in ("source", "projected", "difference", "copied_keys"):
                payload[f"as_copy_{group}_{name}"] = values[name]

    # Keep the temporary file on the destination filesystem: NAS and /tmp can
    # be different mounts, where os.replace would fail with EXDEV.
    with tempfile.NamedTemporaryFile(suffix=".npz", dir=numeric_dir, delete=False) as tmp:
        tmp_npz = tmp.name
    try:
        np.savez_compressed(tmp_npz, **payload)
        os.replace(tmp_npz, os.path.join(numeric_dir, f"{prefix}.npz"))
    finally:
        if os.path.exists(tmp_npz):
            os.unlink(tmp_npz)

    geometry: RoboTwinMosaicGeometry = result["geometry"]
    metadata = {
        "version": 2,
        "step_idx": int(step_idx),
        "layer_idx": int(layer_idx),
        "head_idx": None if head_idx is None else int(head_idx),
        "display": "turbo, 5th-99th percentile contrast; white 80%-mass contour shown only when support occupies <=35% of cells; raw probabilities remain in NPZ",
        "camera_layout": {
            "image_hw": list(geometry.image_hw), "grid_hw": list(geometry.grid_hw),
            "head_height_px": geometry.head_height_px,
            "wrist_split_x_px": geometry.wrist_split_x_px,
            "head_rows": geometry.head_rows,
            "wrist_split_col": geometry.wrist_split_col,
        },
        "vggt_patch_grid_hw": list(result["patch_grid_hw"]),
        "vggt_patch_size": result["spatial_patch_size"],
        "vggt_effective_hw": list(result["spatial_effective_hw"]),
        "vggt_uncovered_bottom_right_px": [
            result["head_image"].shape[0] - result["spatial_effective_hw"][0],
            result["head_image"].shape[1] - result["spatial_effective_hw"][1],
        ],
        "metrics": result["metrics"],
    }
    if "head_moe_gains" in attn_info:
        metadata["attention_semantics"] = attn_info["attention_semantics"]
        metadata["display"] = "Conditional spatial heatmaps; NPZ stores gate-scaled weights, head gains, and pre-gate probabilities"
    if "vs_moe_mode" in attn_info:
        metadata["attention_semantics"] = attn_info["attention_semantics"]
        metadata["display"] = "Source attribution heatmaps; NPZ stores actual expert contributions and router weights"
    if copy_validation is not None:
        metadata["as_copy_validation"] = {
            "mode": copy_validation["mode"],
            "groups": {
                group: {key: value for key, value in values.items() if key not in {
                    "source", "projected", "difference", "copied_keys"
                }}
                for group, values in copy_validation["groups"].items()
            },
        }
    with open(os.path.join(numeric_dir, f"{prefix}.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, allow_nan=True)

    if not skip_image:
        import matplotlib.pyplot as plt

        os.makedirs(image_dir, exist_ok=True)
        groups = list(result["groups"].keys())
        fig, axes = plt.subplots(len(groups), 5, figsize=(18, 3.5 * len(groups)), squeeze=False)
        pixel_slices = geometry.pixel_slices()
        grid_slices = geometry.grid_slices()
        for row, group in enumerate(groups):
            maps = result["groups"][group]
            _plot_overlay(axes[row, 0], result["mosaic"], maps["video_conditional"])
            axes[row, 0].axhline(geometry.head_height_px - 0.5, color="white", lw=1.2)
            axes[row, 0].plot(
                [geometry.wrist_split_x_px - 0.5] * 2,
                [geometry.head_height_px, geometry.image_hw[0]], color="white", lw=1.2,
            )
            axes[row, 0].set_title(f"{group}: Wan all cameras")
            axes[row, 0].axis("off")
            for col, camera in enumerate(("head", "left_wrist", "right_wrist"), start=1):
                ps, gs = pixel_slices[camera], grid_slices[camera]
                crop = result["mosaic"][ps]
                _plot_overlay(axes[row, col], crop, maps["video_conditional"][gs])
                mass = result["metrics"][group]["video_region_mass"][camera]
                axes[row, col].set_title(f"Wan {camera} · absolute mass={mass:.3f}")
                axes[row, col].axis("off")
            _plot_overlay(axes[row, 4], result["head_effective_image"], maps["spatial_conditional"])
            agreement = result["metrics"][group]["head_cross_path_agreement"]
            axes[row, 4].set_title(
                f"VGGT spatial→head ({result['patch_grid_hw'][0]}×{result['patch_grid_hw'][1]}) · "
                f"mass={result['metrics'][group]['spatial_projected']['mass']:.3f}\n"
                f"vs Wan-head cosine={agreement['cosine_similarity']:.3f}, JS={agreement['js_divergence']:.3f}"
            )
            axes[row, 4].axis("off")
        fig.suptitle(
            f"Geometry-aware action attention · step={step_idx}, layer={layer_idx}, {head_suffix}\n"
            + ("Source attribution; actual expert contributions and gates are saved in NPZ"
               if "vs_moe_mode" in attn_info else
               "Rows retain action timing; gate-scaled weights and gains are saved in NPZ"
               if "head_moe_gains" in attn_info
               else "Rows retain action timing; probabilities are saved unmodified in NPZ"),
            fontsize=13,
        )
        fig.tight_layout()
        fig.savefig(os.path.join(image_dir, f"{prefix}.png"), dpi=170, bbox_inches="tight")
        plt.close(fig)

        if copy_validation is not None:
            copy_dir = os.path.join(save_dir, "projection_v2", "as_copy_validation")
            os.makedirs(copy_dir, exist_ok=True)
            copy_groups = list(copy_validation["groups"].items())
            fig, axes = plt.subplots(
                len(copy_groups), 3, figsize=(12, 3.6 * len(copy_groups)), squeeze=False
            )
            for row, (group, values) in enumerate(copy_groups):
                _plot_overlay(axes[row, 0], result["head_effective_image"], values["source"])
                axes[row, 0].set_title(f"{group}: copied source A→V(head)")
                axes[row, 0].axis("off")
                _plot_overlay(
                    axes[row, 1], result["head_effective_image"], values["projected"]
                )
                agreement = values["agreement"]
                axes[row, 1].set_title(
                    f"effective copied A→S · cos={agreement['cosine_similarity']:.4f}\n"
                    f"mass error={values['mass_abs_error']:.2e}"
                )
                axes[row, 1].axis("off")
                im = axes[row, 2].imshow(values["difference"], cmap="magma")
                axes[row, 2].set_title(
                    f"|conditional difference| · max={values['max_abs_error']:.2e}"
                )
                axes[row, 2].axis("off")
                fig.colorbar(im, ax=axes[row, 2], fraction=0.046, pad=0.04)
            fig.suptitle(
                f"AS-copy validation · {copy_validation['mode']} · step={step_idx}, "
                f"layer={layer_idx}, {head_suffix}",
                fontsize=13,
            )
            fig.tight_layout()
            fig.savefig(os.path.join(copy_dir, f"{prefix}.png"), dpi=170, bbox_inches="tight")
            plt.close(fig)
    return metadata
