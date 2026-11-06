"""Attention visualization for MoT action ↔ video / spatial (3D) attention.

Latent view
  - Heatmaps with BOTH axes as latent/token indices; cell = attention weight.
  - Separate panels per modality (vision/video, spatial, action), width ∝ length.

Image view
  - Video: Wan latent grid (when tokens map to HxW).
  - Spatial: project action→spatial-latents through Perceiver latent→patch
    attention onto the VGGT image (not a fake reshape of latents).
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from fastwam.utils.logging_config import get_logger

logger = get_logger(__name__)

MODALITY_DISPLAY = {
    "video": "vision/video",
    "spatial": "spatial",
    "action": "action",
    "depth": "depth",
}
MODALITY_COLORS = {
    "video": "#4C72B0",
    "spatial": "#55A868",
    "action": "#C44E52",
    "depth": "#8172B3",
}


_ATTN_VIS_CALLS = 0


def _action_query_groups(num_queries: int) -> Dict[str, np.ndarray]:
    """Return stable all/early/middle/late action-query index groups."""
    indices = np.arange(int(num_queries), dtype=np.int64)
    groups: Dict[str, np.ndarray] = {"all": indices}
    for name, chunk in zip(("early", "middle", "late"), np.array_split(indices, 3)):
        if chunk.size:
            groups[name] = chunk
    return groups


def parse_vis_layers_spec(
    spec: Union[str, Sequence[int], None],
    num_layers: int,
) -> List[int]:
    """Parse layer selection for attn vis.

    Accepts:
      - ``all`` / ``*`` / ``:``  → every layer in ``[0, num_layers)``
      - comma list: ``0,14,29``
      - ranges: ``0-29`` or ``0:29`` (inclusive)
      - mixes: ``0,5,10-15,29``
      - negative indices: ``-1`` → last layer
      - a Python sequence of ints (same rules for negatives)
    """
    if num_layers <= 0:
        return []

    def _clamp(idx: int) -> Optional[int]:
        if idx < 0:
            idx = num_layers + idx
        if 0 <= idx < num_layers:
            return idx
        return None

    if spec is None:
        return []

    if isinstance(spec, (list, tuple, set)):
        out: List[int] = []
        for x in spec:
            if isinstance(x, str):
                out.extend(parse_vis_layers_spec(x, num_layers))
                continue
            c = _clamp(int(x))
            if c is not None:
                out.append(c)
        return sorted(set(out))

    raw = str(spec).strip()
    if not raw:
        return []
    low = raw.lower()
    if low in ("all", "*", ":"):
        return list(range(num_layers))

    out = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        pl = part.lower()
        if pl in ("all", "*", ":"):
            return list(range(num_layers))
        # Plain int (incl. negatives like -1) before range parsing.
        try:
            if part.count("-") == 0 and part.count(":") == 0:
                c = _clamp(int(part))
                if c is not None:
                    out.append(c)
                continue
            if part.count("-") == 1 and part.startswith("-") and part[1:].isdigit():
                c = _clamp(int(part))
                if c is not None:
                    out.append(c)
                continue
        except ValueError:
            pass
        if "-" in part or ":" in part:
            sep = ":" if ":" in part else "-"
            left, right = part.split(sep, 1)
            start = int(left) if left.strip() != "" else 0
            end = int(right) if right.strip() != "" else (num_layers - 1)
            if start < 0:
                start = num_layers + start
            if end < 0:
                end = num_layers + end
            if start > end:
                start, end = end, start
            for i in range(start, end + 1):
                c = _clamp(i)
                if c is not None:
                    out.append(c)
        else:
            c = _clamp(int(part))
            if c is not None:
                out.append(c)
    return sorted(set(out))


def resolve_attn_vis_config(
    vis_dir: Optional[str] = None,
    vis_steps: Optional[Sequence[int]] = None,
    vis_layers: Optional[Sequence[int]] = None,
    num_inference_steps: int = 20,
    num_layers: int = 30,
    num_heads: int = 24,
    enable_attn_vis: Optional[bool] = None,
    vis_heads: Optional[Sequence[int]] = None,
    per_head: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    """Resolve attn-vis config.

    Env knobs:
      FASTWAM_ATTN_VIS_DIR / ATTN_VIS_DIR   output root (required to enable)
      FASTWAM_ATTN_VIS_STEPS                e.g. ``0,2,4,6,8,9`` or ``0,-1``
      FASTWAM_ATTN_VIS_LAYERS               e.g. ``0,14,29`` (default) or ``all``
      FASTWAM_ATTN_VIS_PER_HEAD             ``1`` → dump each head (no head-average fig)
      FASTWAM_ATTN_VIS_HEADS                ``all`` (default when per-head) or ``0,1,5-7``
      FASTWAM_ATTN_VIS_MAX_CALLS            max infer_action dumps (default: unlimited)
      FASTWAM_ATTN_VIS_SKIP_IMAGE           ``1`` → only latent matrix + numeric npz
    """
    global _ATTN_VIS_CALLS

    if enable_attn_vis is False:
        return None

    root = vis_dir or os.environ.get("FASTWAM_ATTN_VIS_DIR") or os.environ.get("ATTN_VIS_DIR")
    if not root:
        return None

    max_raw = os.environ.get("FASTWAM_ATTN_VIS_MAX_CALLS", "").strip()
    if max_raw:
        max_calls = int(max_raw)
        if _ATTN_VIS_CALLS >= max_calls:
            return None

    if vis_steps is None:
        raw = os.environ.get("FASTWAM_ATTN_VIS_STEPS", "0,-1")
        vis_steps = [int(x) for x in raw.split(",") if x.strip() != ""]
    if vis_layers is None:
        raw = os.environ.get("FASTWAM_ATTN_VIS_LAYERS", "0,14,29")
        vis_layers = parse_vis_layers_spec(raw, num_layers)
    else:
        vis_layers = parse_vis_layers_spec(vis_layers, num_layers)

    steps: List[int] = []
    for s in vis_steps:
        s = int(s)
        if s < 0:
            s = num_inference_steps + s
        if 0 <= s < num_inference_steps:
            steps.append(s)
    layers = list(vis_layers)
    if not steps or not layers:
        logger.warning("Attention vis enabled but no valid steps/layers; skipping.")
        return None

    skip_image = os.environ.get("FASTWAM_ATTN_VIS_SKIP_IMAGE", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "y",
    }

    heads_env = os.environ.get("FASTWAM_ATTN_VIS_HEADS", "").strip()
    per_head_env = os.environ.get("FASTWAM_ATTN_VIS_PER_HEAD", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "y",
    }
    if per_head is None:
        per_head = bool(per_head_env or heads_env or (vis_heads is not None))
    resolved_heads: Optional[List[int]] = None
    if per_head:
        if vis_heads is not None:
            resolved_heads = parse_vis_layers_spec(vis_heads, num_heads)
        elif heads_env:
            resolved_heads = parse_vis_layers_spec(heads_env, num_heads)
        else:
            resolved_heads = list(range(num_heads))
        if not resolved_heads:
            logger.warning("Attention per-head vis enabled but no valid heads; skipping.")
            return None
        # Per-head dumps are heavy; default skip image overlays unless explicitly set.
        if "FASTWAM_ATTN_VIS_SKIP_IMAGE" not in os.environ:
            skip_image = True

    _ATTN_VIS_CALLS += 1
    return {
        "vis_dir": root,
        "vis_steps": set(steps),
        "vis_layers": set(layers),
        "vis_heads": set(resolved_heads) if resolved_heads is not None else None,
        "per_head": bool(per_head),
        "skip_image": skip_image,
        "projection": os.environ.get("FASTWAM_ATTN_PROJECTION", "v2").strip().lower(),
        "call_idx": _ATTN_VIS_CALLS,
    }


def _to_uint8_image(image: torch.Tensor) -> np.ndarray:
    x = image.detach().float().cpu()
    if x.ndim == 4:
        x = x[0]
    if x.ndim != 3:
        raise ValueError(f"Expected CHW image, got {tuple(x.shape)}")
    if x.shape[0] in (1, 3):
        x = x.permute(1, 2, 0)
    x = x.numpy()
    if x.min() < -0.01:
        x = (x + 1.0) * 0.5
    x = np.clip(x, 0.0, 1.0)
    return (x * 255.0).astype(np.uint8)


def _overlay_heatmap_sharp(
    image_hwc: np.ndarray,
    heat: np.ndarray,
    alpha: float = 0.55,
) -> np.ndarray:
    """NEAREST upsample (no blur) + attention-gated blend."""
    import matplotlib.cm as cm
    from PIL import Image as PILImage

    h, w = image_hwc.shape[:2]
    heat = np.asarray(heat, dtype=np.float32)
    heat = heat - heat.min()
    heat = heat / (float(heat.max()) + 1e-8)
    heat_img = PILImage.fromarray((heat * 255).astype(np.uint8)).resize(
        (w, h), resample=PILImage.NEAREST
    )
    heat_r = np.asarray(heat_img).astype(np.float32) / 255.0
    colored = cm.magma(heat_r)[..., :3]
    base = image_hwc.astype(np.float32) / 255.0
    if base.shape[-1] == 1:
        base = np.repeat(base, 3, axis=-1)
    weight = alpha * heat_r[..., None]
    out = (1.0 - weight) * base + weight * colored
    return (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)


def _infer_patch_grid(n_tokens: int, image_hw: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
    """Infer (ph, pw) for VGGT/DINO patch tokens (patch=14)."""
    if image_hw is not None:
        h, w = image_hw
        ph, pw = max(h // 14, 1), max(w // 14, 1)
        if ph * pw == n_tokens:
            return ph, pw
        # multi-view packed: V * ph * pw
        if ph * pw > 0 and n_tokens % (ph * pw) == 0:
            return ph, pw
    side = int(round(np.sqrt(n_tokens)))
    if side * side == n_tokens:
        return side, side
    for h in range(int(np.sqrt(n_tokens)) + 1, 0, -1):
        if n_tokens % h == 0:
            return h, n_tokens // h
    return None


def _action_key_slices(
    expert_order: Sequence[str],
    seq_lens: Sequence[int],
) -> Dict[str, slice]:
    out: Dict[str, slice] = {}
    start = 0
    for name, n in zip(expert_order, seq_lens):
        out[name] = slice(start, start + int(n))
        start += int(n)
    return out


def extract_action_to_key_attn(
    attn_info: Dict[str, Any],
    head_idx: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, slice], List[str], List[int]]:
    """Extract action→key attention.

    head_idx=None → use head-averaged ``attn_weights_avg``.
    head_idx=int → use that head from ``attn_weights`` (B,H,Sq,Sk).
    """
    if head_idx is None:
        attn = attn_info["attn_weights_avg"][0].float().cpu().numpy()  # (Sq, Sk)
    else:
        w = attn_info.get("attn_weights")
        if w is None:
            raise ValueError("per-head vis requires attn_info['attn_weights']")
        hi = int(head_idx)
        if hi < 0 or hi >= int(w.shape[1]):
            raise ValueError(f"head_idx={hi} out of range for H={int(w.shape[1])}")
        attn = w[0, hi].float().cpu().numpy()  # (Sq, Sk)

    key_order = list(attn_info.get("key_expert_order") or attn_info["expert_order"])
    key_lens = [int(x) for x in (attn_info.get("key_seq_lens") or attn_info["seq_lens"])]
    key_slices = _action_key_slices(key_order, key_lens)

    query_mode = attn_info.get("query_mode", "auto")
    action_query_len = (
        key_slices["action"].stop - key_slices["action"].start
        if "action" in key_slices
        else None
    )
    # Some cached-KV branches record the legacy default query_mode="joint"
    # although Q contains only action rows. Shape is authoritative in that
    # case: action queries have the same count as the action suffix in K.
    if (
        query_mode == "action_only"
        or (query_mode == "auto" and attn.shape[0] != attn.shape[1])
        or (action_query_len is not None and attn.shape[0] == action_query_len)
    ):
        action_attn = attn
    elif "action" in key_slices:
        action_attn = attn[key_slices["action"], :]
    else:
        action_attn = attn[-key_lens[-1] :, :]

    return action_attn, key_slices, key_order, key_lens


def _ordered_modalities(
    key_order: Sequence[str],
    key_slices: Dict[str, slice],
) -> List[str]:
    preferred = ["video", "spatial", "depth", "action"]
    names = [n for n in preferred if n in key_slices]
    for n in key_order:
        if n in key_slices and n not in names:
            names.append(n)
    return names


def _as_numpy_2d(x: Union[torch.Tensor, np.ndarray, None]) -> Optional[np.ndarray]:
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        x = x.detach().float().cpu().numpy()
    x = np.asarray(x, dtype=np.float32)
    while x.ndim > 2:
        x = x[0]
    return x


def _num_recorded_heads(attn_info: Dict[str, Any]) -> int:
    w = attn_info.get("attn_weights")
    if isinstance(w, torch.Tensor) and w.ndim >= 2:
        return int(w.shape[1])
    return 0


def save_layers_routing_overview(
    attn_infos: Sequence[Dict[str, Any]],
    save_dir: str,
    step_idx: int,
    tag: str = "",
) -> None:
    """One figure: modality routing mass across all recorded layers for a step."""
    if len(attn_infos) < 2:
        return

    import matplotlib.pyplot as plt

    rows: List[Tuple[int, Dict[str, float]]] = []
    modal_names: List[str] = []
    for info in sorted(attn_infos, key=lambda x: int(x["layer_idx"])):
        action_attn, key_slices, key_order, _ = extract_action_to_key_attn(info)
        names = _ordered_modalities(key_order, key_slices)
        if not modal_names:
            modal_names = names
        masses = {
            n: float(action_attn[:, key_slices[n]].sum(axis=-1).mean())
            for n in names
            if n in key_slices
        }
        rows.append((int(info["layer_idx"]), masses))

    if not rows or not modal_names:
        return

    layer_ids = [r[0] for r in rows]
    mat = np.asarray(
        [[r[1].get(n, 0.0) for n in modal_names] for r in rows],
        dtype=np.float32,
    )  # (L, M)

    prefix = f"step{step_idx:02d}"
    if tag:
        prefix = f"{tag}_{prefix}"
    overview_dir = os.path.join(save_dir, "overview")
    os.makedirs(overview_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, max(4.0, 0.22 * len(layer_ids) + 2.5)))
    ax = axes[0]
    im = ax.imshow(mat, cmap="magma", aspect="auto", interpolation="nearest", vmin=0.0, vmax=1.0)
    ax.set_yticks(range(len(layer_ids)))
    ax.set_yticklabels([f"L{i:02d}" for i in layer_ids], fontsize=8)
    ax.set_xticks(range(len(modal_names)))
    ax.set_xticklabels([MODALITY_DISPLAY.get(n, n) for n in modal_names], fontsize=9)
    ax.set_xlabel("modality")
    ax.set_ylabel("layer")
    ax.set_title("mean attention mass (action → modality)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax2 = axes[1]
    for j, name in enumerate(modal_names):
        ax2.plot(
            layer_ids,
            mat[:, j],
            marker="o",
            markersize=3.5,
            linewidth=1.6,
            color=MODALITY_COLORS.get(name, "#888888"),
            label=MODALITY_DISPLAY.get(name, name),
        )
    ax2.set_ylim(0.0, 1.05)
    ax2.set_xlabel("layer")
    ax2.set_ylabel("mean mass")
    ax2.set_title("routing vs layer")
    ax2.legend(fontsize=8, loc="best")
    ax2.grid(True, alpha=0.25)
    fig.suptitle(f"All-layer routing · step={step_idx} · {len(layer_ids)} layers", fontsize=13)
    fig.tight_layout()
    out_png = os.path.join(overview_dir, f"{prefix}_layers_routing.png")
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    np.savez_compressed(
        os.path.join(overview_dir, f"{prefix}_layers_routing.npz"),
        layer_idx=np.asarray(layer_ids, dtype=np.int32),
        modality_names=np.asarray(modal_names),
        modality_mass=mat,
    )
    logger.info(f"Saved all-layer routing overview: {out_png}")


def save_heads_routing_overview(
    attn_info: Dict[str, Any],
    save_dir: str,
    step_idx: int,
    layer_idx: int,
    head_indices: Sequence[int],
    tag: str = "",
) -> None:
    """One figure: modality routing mass across heads for a single layer."""
    if len(head_indices) < 2:
        return

    import matplotlib.pyplot as plt

    modal_names: List[str] = []
    rows: List[Tuple[int, Dict[str, float]]] = []
    for hi in head_indices:
        action_attn, key_slices, key_order, _ = extract_action_to_key_attn(attn_info, head_idx=int(hi))
        names = _ordered_modalities(key_order, key_slices)
        if not modal_names:
            modal_names = names
        masses = {
            n: float(action_attn[:, key_slices[n]].sum(axis=-1).mean())
            for n in names
            if n in key_slices
        }
        rows.append((int(hi), masses))

    if not rows or not modal_names:
        return

    head_ids = [r[0] for r in rows]
    mat = np.asarray(
        [[r[1].get(n, 0.0) for n in modal_names] for r in rows],
        dtype=np.float32,
    )

    prefix = f"step{step_idx:02d}_layer{layer_idx:02d}"
    if tag:
        prefix = f"{tag}_{prefix}"
    overview_dir = os.path.join(save_dir, "overview")
    os.makedirs(overview_dir, exist_ok=True)

    fig_h = max(4.0, 0.28 * len(head_ids) + 2.0)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, fig_h))
    ax = axes[0]
    im = ax.imshow(mat, cmap="magma", aspect="auto", interpolation="nearest", vmin=0.0, vmax=1.0)
    ax.set_yticks(range(len(head_ids)))
    ax.set_yticklabels([f"H{i:02d}" for i in head_ids], fontsize=7)
    ax.set_xticks(range(len(modal_names)))
    ax.set_xticklabels([MODALITY_DISPLAY.get(n, n) for n in modal_names], fontsize=9)
    ax.set_xlabel("modality")
    ax.set_ylabel("head")
    ax.set_title(f"layer {layer_idx}: mean mass per head")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax2 = axes[1]
    for j, name in enumerate(modal_names):
        ax2.plot(
            head_ids,
            mat[:, j],
            marker="o",
            markersize=3.0,
            linewidth=1.4,
            color=MODALITY_COLORS.get(name, "#888888"),
            label=MODALITY_DISPLAY.get(name, name),
        )
    ax2.set_ylim(0.0, 1.05)
    ax2.set_xlabel("head")
    ax2.set_ylabel("mean mass")
    ax2.set_title("routing vs head")
    ax2.legend(fontsize=8, loc="best")
    ax2.grid(True, alpha=0.25)
    fig.suptitle(
        f"Per-head routing · step={step_idx} layer={layer_idx} · {len(head_ids)} heads",
        fontsize=13,
    )
    fig.tight_layout()
    out_png = os.path.join(overview_dir, f"{prefix}_heads_routing.png")
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    np.savez_compressed(
        os.path.join(overview_dir, f"{prefix}_heads_routing.npz"),
        head_idx=np.asarray(head_ids, dtype=np.int32),
        modality_names=np.asarray(modal_names),
        modality_mass=mat,
        layer_idx=np.int32(layer_idx),
        step_idx=np.int32(step_idx),
    )
    logger.info(f"Saved per-head routing overview: {out_png}")


def dump_recorded_action_attentions(
    weights: Sequence[Dict[str, Any]],
    vis_layers: Any,
    save_dir: str,
    step_idx: int,
    *,
    skip_image: bool = False,
    write_overview: bool = True,
    per_head: bool = False,
    vis_heads: Any = None,
    **save_kwargs: Any,
) -> List[Dict[str, Any]]:
    """Save per-layer (and optionally per-head) vis for recorded MoT weights.

    When ``per_head=True``, only write each head separately (no head-average matrix).
    """
    layer_set = set(int(x) for x in vis_layers) if vis_layers is not None else None
    kept: List[Dict[str, Any]] = []
    tag = str(save_kwargs.get("tag", "") or "")

    for info in weights:
        li = int(info["layer_idx"])
        if layer_set is not None and li not in layer_set:
            continue
        kept.append(info)

        if per_head:
            n_heads = _num_recorded_heads(info)
            if vis_heads is None:
                head_list = list(range(n_heads))
            else:
                head_list = sorted({int(h) for h in vis_heads if 0 <= int(h) < n_heads})
            for hi in head_list:
                save_action_attention_visualizations(
                    attn_info=info,
                    save_dir=save_dir,
                    step_idx=step_idx,
                    layer_idx=li,
                    head_idx=hi,
                    skip_image=skip_image,
                    **save_kwargs,
                )
            if write_overview and len(head_list) >= 2:
                save_heads_routing_overview(
                    info,
                    save_dir=save_dir,
                    step_idx=step_idx,
                    layer_idx=li,
                    head_indices=head_list,
                    tag=tag,
                )
        else:
            save_action_attention_visualizations(
                attn_info=info,
                save_dir=save_dir,
                step_idx=step_idx,
                layer_idx=li,
                head_idx=None,
                skip_image=skip_image,
                **save_kwargs,
            )

    if write_overview and (not per_head) and len(kept) >= 2:
        save_layers_routing_overview(
            kept,
            save_dir=save_dir,
            step_idx=step_idx,
            tag=tag,
        )
    return kept


def save_action_attention_visualizations(
    attn_info: Dict[str, Any],
    save_dir: str,
    step_idx: int,
    layer_idx: int,
    input_image: Optional[torch.Tensor] = None,
    vggt_image: Optional[torch.Tensor] = None,
    video_grid_hw: Optional[Tuple[int, int]] = None,
    video_tokens_per_frame: Optional[int] = None,
    tag: str = "",
    spatial_latent_to_patch_attn: Union[torch.Tensor, np.ndarray, None] = None,
    spatial_raw_tokens: Optional[int] = None,
    skip_image: bool = False,
    head_idx: Optional[int] = None,
) -> None:
    """Save latent index×index heatmaps and image overlays.

    head_idx=None → head-averaged attention; otherwise a single head.
    """
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    action_attn, key_slices, key_order, key_lens = extract_action_to_key_attn(
        attn_info, head_idx=head_idx
    )
    # action_attn: (Sa, Sk) — Sa = action latent indices, Sk = concatenated key indices
    sa, sk = action_attn.shape
    if head_idx is None:
        prefix = f"step{step_idx:02d}_layer{layer_idx:02d}"
        head_label = "head-avg"
    else:
        prefix = f"step{step_idx:02d}_layer{layer_idx:02d}_head{int(head_idx):02d}"
        head_label = f"head={int(head_idx):02d}"
    if tag:
        prefix = f"{tag}_{prefix}"

    latent_dir = os.path.join(save_dir, "latent")
    image_dir = os.path.join(save_dir, "image")
    os.makedirs(latent_dir, exist_ok=True)
    if not skip_image:
        os.makedirs(image_dir, exist_ok=True)

    modal_names = _ordered_modalities(key_order, key_slices)
    modal_lens = {n: int(key_slices[n].stop - key_slices[n].start) for n in modal_names}
    masses = [float(action_attn[:, key_slices[n]].sum(axis=-1).mean()) for n in modal_names]

    # =====================================================================
    # Numeric dump: action→key attention (softmax over keys, not values)
    # =====================================================================
    numeric_dir = os.path.join(save_dir, "numeric")
    os.makedirs(numeric_dir, exist_ok=True)
    npz_payload: Dict[str, Any] = {
        "action_to_key_attn": np.asarray(action_attn, dtype=np.float32),  # (Sa, Sk)
        "key_expert_order": np.asarray(key_order),
        "key_seq_lens": np.asarray(key_lens, dtype=np.int32),
        "modality_names": np.asarray(modal_names),
        "modality_mass_mean": np.asarray(masses, dtype=np.float32),
        "layer_idx": np.int32(layer_idx),
        "step_idx": np.int32(step_idx),
        "head_idx": np.int32(-1 if head_idx is None else int(head_idx)),
        "head_mode": np.asarray(head_label),
        "query_mode": np.asarray(str(attn_info.get("query_mode", ""))),
        "note": np.asarray(
            "action_to_key_attn[i,j] = attention weight from action query i onto key j "
            "(softmax over keys; values are only used to form the attended output)"
        ),
    }
    if "head_moe_gains" in attn_info:
        from .yrc_head_moe_diagnostics import head_moe_numeric_payload

        npz_payload.update(head_moe_numeric_payload(attn_info))
    if "vs_moe_mode" in attn_info:
        from .yrc_video_spatial_moe_diagnostics import video_spatial_moe_payload

        npz_payload.update(video_spatial_moe_payload(attn_info))
    for name in modal_names:
        sl = key_slices[name]
        npz_payload[f"key_slice_{name}_start"] = np.int32(sl.start)
        npz_payload[f"key_slice_{name}_stop"] = np.int32(sl.stop)
        # Per-action mass on this modality + mean key profile
        mod = action_attn[:, sl]
        npz_payload[f"action_to_{name}_mass"] = np.asarray(mod.sum(axis=-1), dtype=np.float32)  # (Sa,)
        npz_payload[f"action_to_{name}_mean"] = np.asarray(mod.mean(axis=0), dtype=np.float32)  # (Nk,)

    # Direct raw-Omega variants do not expose Omega as a key in the shared
    # MoT softmax.  Their effective action→Omega weights are transported from
    # action→head-video and recorded separately by MoTVideoGuidedRawOmega.
    # Preserve those weights explicitly rather than presenting the missing
    # native action→spatial key slice as the model's spatial readout.
    def _select_direct(value: Any, field: str) -> np.ndarray:
        if torch.is_tensor(value):
            value = value.detach().float().cpu().numpy()
        array = np.asarray(value, dtype=np.float32)
        if array.ndim != 4 or array.shape[0] != 1:
            raise ValueError(f"{field} must be [1,H,A,K], got {array.shape}")
        array = array[0]
        if head_idx is None:
            return array.mean(axis=0)
        if int(head_idx) >= array.shape[0]:
            raise ValueError(
                f"{field} requested head {head_idx}, but only {array.shape[0]} heads exist."
            )
        return array[int(head_idx)]

    direct_video_head = None
    direct_omega_raw = None
    direct_routing_mass = None
    direct_gate_scalar = float("nan")
    if "vgro_attn_video_head" in attn_info or "vgro_attn_omega_raw" in attn_info:
        required = {"vgro_attn_video_head", "vgro_attn_omega_raw", "vgro_routing_mass"}
        missing = sorted(required - set(attn_info))
        if missing:
            raise ValueError(f"Incomplete Direct raw-Omega recorder fields: {missing}")
        direct_video_head = _select_direct(
            attn_info["vgro_attn_video_head"], "vgro_attn_video_head"
        )
        direct_omega_raw = _select_direct(
            attn_info["vgro_attn_omega_raw"], "vgro_attn_omega_raw"
        )
        direct_routing_mass = _select_direct(
            attn_info["vgro_routing_mass"], "vgro_routing_mass"
        )
        if direct_video_head.shape[0] != sa or direct_omega_raw.shape[0] != sa:
            raise ValueError(
                "Direct recorder action length disagrees with shared attention: "
                f"video={direct_video_head.shape}, omega={direct_omega_raw.shape}, Sa={sa}."
            )
        npz_payload["effective_action_to_video_head_attn"] = direct_video_head
        npz_payload["effective_action_to_raw_omega_attn"] = direct_omega_raw
        npz_payload["effective_raw_omega_routing_mass"] = direct_routing_mass
        gate = attn_info.get("vgro_gate")
        if gate is not None:
            if torch.is_tensor(gate):
                gate = gate.detach().float().cpu().numpy()
            gate = np.asarray(gate, dtype=np.float32)
            direct_gate_scalar = float(gate.mean())
            npz_payload["effective_raw_omega_gate"] = gate
        npz_payload["effective_raw_omega_note"] = np.asarray(
            "The raw-Omega distribution is transported from action→head-video. "
            "It is an overlapping value-memory readout, not a separate MoT softmax modality."
        )

    # Also keep head-averaged full buffer shape metadata if present
    raw_avg = attn_info.get("attn_weights_avg")
    if isinstance(raw_avg, torch.Tensor):
        npz_payload["attn_weights_avg_shape"] = np.asarray(tuple(raw_avg.shape), dtype=np.int32)

    # =====================================================================
    # Latent: ONE combined Sa × Sk matrix; mark modality spans in total keys
    # =====================================================================
    fig_w = max(12.0, 0.035 * sk + 5.0)
    fig = plt.figure(figsize=(fig_w, 5.6))
    gs = GridSpec(1, 2, width_ratios=[4.0, 1.0], wspace=0.28)
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(
        action_attn,
        cmap="magma",
        aspect="auto",
        interpolation="nearest",
        origin="upper",
    )
    # Boundaries + span labels on the total key axis
    for name in modal_names:
        sl = key_slices[name]
        n = modal_lens[name]
        if sl.start > 0:
            ax.axvline(sl.start - 0.5, color="white", linewidth=1.4)
        mid = 0.5 * (sl.start + sl.stop - 1)
        ax.text(
            mid,
            -0.03 * sa,
            f"{MODALITY_DISPLAY.get(name, name)}\n"
            f"[{sl.start}:{sl.stop})  N={n}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="white",
            bbox=dict(
                boxstyle="round,pad=0.3",
                facecolor=MODALITY_COLORS.get(name, "#666666"),
                edgecolor="none",
                alpha=0.95,
            ),
            clip_on=False,
        )
    ax.set_xlim(-0.5, sk - 0.5)
    ax.set_ylim(sa - 0.5, -0.5)
    ax.set_xlabel(f"total key latent index  (Sk={sk}, concatenated)")
    ax.set_ylabel(f"action latent index  (Sa={sa})")
    ax.set_yticks(np.linspace(0, max(sa - 1, 0), num=min(sa, 8), dtype=int))
    # X ticks at modality starts + end
    xticks = [key_slices[n].start for n in modal_names] + [sk - 1]
    ax.set_xticks(sorted(set(xticks)))
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="attention")
    ax.set_title("cell = attention  |  colored labels = modality spans in total keys")

    ax2 = fig.add_subplot(gs[0, 1])
    labels = [
        f"{MODALITY_DISPLAY.get(n, n)}\n[{key_slices[n].start}:{key_slices[n].stop})\nN={modal_lens[n]}"
        for n in modal_names
    ]
    colors = [MODALITY_COLORS.get(n, "#888888") for n in modal_names]
    ax2.barh(range(len(modal_names) - 1, -1, -1), masses[::-1], color=colors[::-1])
    ax2.set_yticks(range(len(modal_names) - 1, -1, -1))
    ax2.set_yticklabels(labels[::-1], fontsize=8)
    mass_limit = max(1.05, 1.1 * max(masses, default=0.0)) if "head_moe_gains" in attn_info else 1.05
    ax2.set_xlim(0.0, mass_limit)
    ax2.set_xlabel("mean mass")
    ax2.set_title("routing")
    for yi, m in zip(range(len(modal_names) - 1, -1, -1), masses[::-1]):
        ax2.text(m + 0.02, yi, f"{m:.3f}", va="center", fontsize=9)
    fig.suptitle(
        f"Action → all keys (one matrix) · step={step_idx} layer={layer_idx} · {head_label}",
        fontsize=13,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(latent_dir, f"{prefix}_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # =====================================================================
    # Image · vision/video (Wan grid)
    # =====================================================================
    if "video" in key_slices and input_image is not None and video_grid_hw is not None:
        h, w = video_grid_hw
        tpf = int(video_tokens_per_frame or (h * w))
        tpf = min(tpf, modal_lens["video"])
        # Mean over action queries → video tokens of first frame
        video_mat = action_attn[:, key_slices["video"]]  # (Sa, Sv)
        first = video_mat.mean(axis=0)[:tpf]
        if first.size == h * w:
            heat = first.reshape(h, w)
            npz_payload["video_first_frame_attn"] = np.asarray(first, dtype=np.float32)
            npz_payload["video_grid_hw"] = np.asarray([h, w], dtype=np.int32)
            if not skip_image:
                base = _to_uint8_image(input_image)
                overlay = _overlay_heatmap_sharp(base, heat)
                fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
                axes[0].imshow(base)
                axes[0].set_title("Wan input")
                axes[0].axis("off")
                im1 = axes[1].imshow(heat, cmap="magma", interpolation="nearest")
                axes[1].set_title(f"Action→vision grid {h}×{w}\n(mean over action indices)")
                axes[1].set_xlabel("grid w index")
                axes[1].set_ylabel("grid h index")
                fig.colorbar(im1, ax=axes[1], fraction=0.046)
                axes[2].imshow(overlay)
                axes[2].set_title("Overlay on Wan image\n(NEAREST, gated)")
                axes[2].axis("off")
                fig.suptitle(
                    f"Image · vision/video · step={step_idx} layer={layer_idx} · {head_label}",
                    fontsize=12,
                )
                fig.tight_layout()
                fig.savefig(os.path.join(image_dir, f"{prefix}_video.png"), dpi=150, bbox_inches="tight")
                plt.close(fig)

    # =====================================================================
    # Image · spatial projected via Perceiver: action→latent → patch → image
    # =====================================================================
    if "spatial" in key_slices:
        spatial_mat = action_attn[:, key_slices["spatial"]]  # (Sa, M)
        m = spatial_mat.shape[1]
        a2s = spatial_mat.mean(axis=0)  # (M,) mean over action indices
        a2s_n = a2s / (a2s.sum() + 1e-8)
        npz_payload["spatial_latent_attn_mean"] = np.asarray(a2s, dtype=np.float32)

        l2p = _as_numpy_2d(spatial_latent_to_patch_attn)  # (M, N_patches) or None
        n_raw = int(spatial_raw_tokens) if spatial_raw_tokens is not None else (l2p.shape[1] if l2p is not None else 0)

        if l2p is not None and l2p.shape[0] == m:
            if l2p.shape[1] != n_raw and n_raw > 0:
                logger.warning(
                    f"spatial_latent_to_patch N={l2p.shape[1]} vs spatial_raw_tokens={n_raw}; using attn width."
                )
            patch_attn = a2s_n @ l2p  # (N_patches,)
            npz_payload["spatial_patch_attn"] = np.asarray(patch_attn, dtype=np.float32)
        else:
            patch_attn = None

        if not skip_image and vggt_image is not None:
            vggt_u8 = _to_uint8_image(vggt_image)
            if patch_attn is not None:
                # Compose: patch_attn[n] = sum_m a2s[m] * latent_to_patch[m, n]
                grid = _infer_patch_grid(patch_attn.size, (vggt_u8.shape[0], vggt_u8.shape[1]))
                if grid is not None:
                    ph, pw = grid
                    per_view = ph * pw
                    n_views = max(patch_attn.size // per_view, 1)
                    # Show up to 3 views side-by-side if multi-view packed
                    n_show = min(n_views, 3)
                    fig, axes = plt.subplots(n_show, 3, figsize=(12, 3.6 * n_show), squeeze=False)
                    for v in range(n_show):
                        chunk = patch_attn[v * per_view : (v + 1) * per_view].reshape(ph, pw)
                        # For single stitched / first-view image we overlay on full vggt;
                        # multi-view: still overlay on same canvas (approx) but label view idx.
                        overlay = _overlay_heatmap_sharp(vggt_u8, chunk)
                        axes[v, 0].imshow(vggt_u8)
                        axes[v, 0].set_title("VGGT image" + (f" (view {v})" if n_views > 1 else ""))
                        axes[v, 0].axis("off")
                        im1 = axes[v, 1].imshow(chunk, cmap="magma", interpolation="nearest")
                        axes[v, 1].set_title(
                            f"Projected patch attn {ph}×{pw}\n"
                            f"= action→spatial(N={m}) ∘ spatial→patch map"
                        )
                        fig.colorbar(im1, ax=axes[v, 1], fraction=0.046)
                        axes[v, 2].imshow(overlay)
                        axes[v, 2].set_title("Overlay on VGGT\n(spatial on original image)")
                        axes[v, 2].axis("off")
                    fig.suptitle(
                        f"Image · spatial (via spatial→patch map) · step={step_idx} "
                        f"layer={layer_idx} · {head_label}",
                        fontsize=12,
                    )
                    fig.tight_layout()
                    fig.savefig(
                        os.path.join(image_dir, f"{prefix}_spatial.png"),
                        dpi=150,
                        bbox_inches="tight",
                    )
                    plt.close(fig)
                else:
                    logger.warning(f"Cannot infer patch grid for N={patch_attn.size}; skip spatial image overlay.")
            else:
                # No perceiver map available — fall back to Sa×M matrix note + reference image
                fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
                im0 = axes[0].imshow(spatial_mat, cmap="magma", aspect="auto", interpolation="nearest")
                axes[0].set_xlabel(f"spatial latent index (N={m})")
                axes[0].set_ylabel(f"action latent index (Sa={sa})")
                axes[0].set_title("Action×spatial attention\n(no Perceiver map → cannot project to pixels)")
                fig.colorbar(im0, ax=axes[0], fraction=0.046)
                axes[1].imshow(vggt_u8)
                axes[1].set_title("VGGT image (reference)")
                axes[1].axis("off")
                fig.suptitle(
                    f"Spatial · step={step_idx} layer={layer_idx} · {head_label}",
                    fontsize=12,
                )
                fig.tight_layout()
                fig.savefig(os.path.join(image_dir, f"{prefix}_spatial.png"), dpi=150, bbox_inches="tight")
                plt.close(fig)

    # =====================================================================
    # Direct raw-Omega · effective action→spatial readout and routing shares
    # =====================================================================
    if direct_omega_raw is not None:
        if direct_omega_raw.shape[1] != 24 * 32:
            raise ValueError(
                "Direct raw-Omega visualization expects 24x32 patches, got "
                f"{direct_omega_raw.shape[1]}."
            )
        if direct_video_head.shape[1] != 8 * 10:
            raise ValueError(
                "Direct raw-Omega visualization expects an 8x10 head grid, got "
                f"{direct_video_head.shape[1]}."
            )
        groups = _action_query_groups(sa)
        direct_group_metrics = []
        if input_image is not None:
            mosaic_u8 = _to_uint8_image(input_image)
            head_height = 2 * mosaic_u8.shape[0] // 3
            head_u8 = mosaic_u8[:head_height]
        else:
            mosaic_u8 = None
            head_u8 = _to_uint8_image(vggt_image) if vggt_image is not None else None

        if not skip_image and head_u8 is not None:
            fig, axes = plt.subplots(len(groups), 4, figsize=(15, 3.45 * len(groups)), squeeze=False)
        for row, (group_name, ids) in enumerate(groups.items()):
            video_head = direct_video_head[ids].mean(axis=0).reshape(8, 10)
            omega_cond = direct_omega_raw[ids].mean(axis=0).reshape(24, 32)
            routing = float(direct_routing_mass[ids].mean())
            base_mass = {
                name: float(action_attn[ids, key_slices[name]].sum(axis=-1).mean())
                for name in modal_names
            }
            video_camera = {"head": 0.0, "left_wrist": 0.0, "right_wrist": 0.0}
            if "video" in key_slices and video_grid_hw == (12, 10):
                first = action_attn[ids, key_slices["video"]].mean(axis=0)[:120].reshape(12, 10)
                video_camera = {
                    "head": float(first[:8].sum()),
                    "left_wrist": float(first[8:, :5].sum()),
                    "right_wrist": float(first[8:, 5:].sum()),
                }
            video_total = max(sum(video_camera.values()), 1e-12)
            camera_within_video = {k: v / video_total for k, v in video_camera.items()}
            direct_group_metrics.append(
                {
                    "group": group_name,
                    "base_modality_mass": base_mass,
                    "camera_mass": video_camera,
                    "camera_within_video": camera_within_video,
                    "effective_raw_omega_routing_mass": routing,
                }
            )
            npz_payload[f"direct_{group_name}_video_head_grid"] = video_head.astype(np.float32)
            npz_payload[f"direct_{group_name}_raw_omega_grid"] = omega_cond.astype(np.float32)
            npz_payload[f"direct_{group_name}_routing_mass"] = np.float32(routing)
            if skip_image or head_u8 is None:
                continue
            axes[row, 0].imshow(head_u8)
            axes[row, 0].set_title(f"{group_name}: head camera")
            axes[row, 0].axis("off")
            axes[row, 1].imshow(_overlay_heatmap_sharp(head_u8, video_head))
            axes[row, 1].set_title("Action→head-video · 8×10")
            axes[row, 1].axis("off")
            axes[row, 2].imshow(_overlay_heatmap_sharp(head_u8, omega_cond))
            axes[row, 2].set_title(
                "Pre-gate effective action→raw-Ω · 24×32\n"
                f"routing mass={routing:.3f}, tanh(gate)={direct_gate_scalar:.2e}"
            )
            axes[row, 2].axis("off")
            labels = [MODALITY_DISPLAY.get(n, n) for n in modal_names]
            values = [base_mass[n] for n in modal_names]
            axes[row, 3].bar(labels, values, color=[MODALITY_COLORS.get(n, "#888") for n in modal_names])
            axes[row, 3].set_ylim(0.0, 1.0)
            axes[row, 3].set_ylabel("exclusive MoT softmax mass")
            axes[row, 3].set_title("Base modality allocation\nΩ is an overlapping readout")
            axes[row, 3].tick_params(axis="x", rotation=20)
        if not skip_image and head_u8 is not None:
            fig.suptitle(
                f"Direct raw-Omega attention · step={step_idx} layer={layer_idx} · {head_label}",
                fontsize=13,
            )
            fig.tight_layout()
            fig.savefig(
                os.path.join(image_dir, f"{prefix}_spatial_effective.png"),
                dpi=170,
                bbox_inches="tight",
            )
            plt.close(fig)

            fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
            group_names = [item["group"] for item in direct_group_metrics]
            x = np.arange(len(group_names))
            width = 0.8 / max(len(modal_names), 1)
            for idx, name in enumerate(modal_names):
                values = [item["base_modality_mass"][name] * 100 for item in direct_group_metrics]
                axes[0].bar(
                    x + (idx - (len(modal_names) - 1) / 2) * width,
                    values,
                    width,
                    label=MODALITY_DISPLAY.get(name, name),
                    color=MODALITY_COLORS.get(name, "#888"),
                )
            axes[0].set_xticks(x, group_names)
            axes[0].set_ylim(0, 100)
            axes[0].set_ylabel("% of shared MoT attention")
            axes[0].set_title("Exclusive base modality allocation")
            axes[0].legend(fontsize=8)
            camera_colors = {"head": "#4ecdc4", "left_wrist": "#f5b642", "right_wrist": "#ef6f91"}
            camera_names = list(camera_colors)
            width = 0.8 / len(camera_names)
            for idx, name in enumerate(camera_names):
                values = [item["camera_within_video"][name] * 100 for item in direct_group_metrics]
                axes[1].bar(
                    x + (idx - 1) * width,
                    values,
                    width,
                    label=name.replace("_", " "),
                    color=camera_colors[name],
                )
            axes[1].set_xticks(x, group_names)
            axes[1].set_ylim(0, 100)
            axes[1].set_ylabel("% within first-frame video")
            axes[1].set_title("Video camera allocation")
            axes[1].legend(fontsize=8)
            routing_values = [
                item["effective_raw_omega_routing_mass"] * 100 for item in direct_group_metrics
            ]
            axes[2].bar(group_names, routing_values, color="#8e79e7")
            axes[2].set_ylim(0, 100)
            axes[2].set_ylabel("% of shared MoT attention")
            axes[2].set_title(
                "Pre-gate raw-Ω routing mass\n"
                f"overlaps head-video; tanh(gate)={direct_gate_scalar:.2e}"
            )
            fig.suptitle(
                f"Direct routing breakdown · step={step_idx} layer={layer_idx} · {head_label}",
                fontsize=13,
            )
            fig.tight_layout()
            fig.savefig(
                os.path.join(image_dir, f"{prefix}_routing_breakdown.png"),
                dpi=170,
                bbox_inches="tight",
            )
            plt.close(fig)

    npz_path = os.path.join(numeric_dir, f"{prefix}_action_to_key.npz")
    try:
        # Write via local NamedTemporaryFile then os.replace — ossfs rejects zip seek
        # used by np.savez_compressed when writing directly to the mount.
        import tempfile

        # Keep the temporary archive on the destination filesystem.  Using
        # /tmp here makes os.replace fail with EXDEV for NAS/OSS outputs and
        # unnecessarily falls back to dozens of loose .npy files.
        with tempfile.NamedTemporaryFile(
            suffix=".npz", dir=numeric_dir, delete=False
        ) as tmp:
            tmp_path = tmp.name
        try:
            np.savez_compressed(tmp_path, **npz_payload)
            os.replace(tmp_path, npz_path)
        except OSError:
            # Fall back: loose .npy (no zip) when even replace/copy is flaky.
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            for key, val in npz_payload.items():
                np.save(os.path.join(numeric_dir, f"{prefix}_{key}.npy"), val)
    except Exception as exc:
        logger.warning("Failed to save numeric attn dump (%s); continuing with figures.", exc)
    logger.info(f"Saved MoT attn vis + numeric under {save_dir} ({prefix})")
