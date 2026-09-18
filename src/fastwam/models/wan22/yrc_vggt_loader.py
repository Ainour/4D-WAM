"""Shared VGGT / VGGT-Omega checkpoint loading."""

from pathlib import Path

import torch
import torch.nn as nn

from fastwam.utils.logging_config import get_logger

logger = get_logger(__name__)

_VGGT_WEIGHT_SUFFIXES = (".pt", ".pth", ".bin", ".safetensors")


def resolve_vggt_type(vggt_pretrained_path: str, vggt_type: str = "auto") -> str:
    """Resolve backend: ``vggt`` (HF dir) vs ``vggt_omega`` (state_dict .pt)."""
    normalized = (vggt_type or "auto").strip().lower().replace("-", "_")
    if normalized in {"vggt", "vggt_omega"}:
        return normalized
    if normalized != "auto":
        raise ValueError(
            f"Unsupported `vggt_type`={vggt_type!r}. Expected one of: auto, vggt, vggt_omega."
        )

    path = Path(vggt_pretrained_path)
    path_str = str(path).lower()
    if "vggt_omega" in path_str or "vggt-omega" in path_str:
        return "vggt_omega"
    if path.is_file() and path.suffix.lower() in _VGGT_WEIGHT_SUFFIXES:
        return "vggt_omega"
    if path.is_dir():
        return "vggt"
    # Path may not exist yet on some machines; fall back to suffix heuristic.
    if path.suffix.lower() in _VGGT_WEIGHT_SUFFIXES:
        return "vggt_omega"
    return "vggt"


def load_vggt(vggt_pretrained_path: str | None, vggt_type: str = "auto") -> nn.Module:
    if not vggt_pretrained_path:
        raise ValueError("`vggt_pretrained_path` is required to load VGGT / VGGT-Omega.")

    resolved = resolve_vggt_type(vggt_pretrained_path, vggt_type=vggt_type)
    logger.info("Loading VGGT backend=%s from %s", resolved, vggt_pretrained_path)

    if resolved == "vggt":
        from vggt.models.vggt import VGGT

        vggt = VGGT.from_pretrained(vggt_pretrained_path)
    else:
        from vggt_omega.models import VGGTOmega

        vggt = VGGTOmega().eval()
        state_dict = torch.load(vggt_pretrained_path, map_location="cpu")
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        vggt.load_state_dict(state_dict)

    for param in vggt.parameters():
        param.requires_grad = False
    return vggt
