"""Heuristic stage labeling + first-deviation stage for fail trajectories."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

STAGE_NAMES = ("approach", "align", "contact", "manipulate", "settle")


def label_stages(
    ee_speed: np.ndarray,
    gripper_mean: np.ndarray,
    gripper_delta: np.ndarray,
    *,
    speed_hi: Optional[float] = None,
    speed_lo: Optional[float] = None,
    grip_open: float = 0.55,
    grip_close: float = 0.35,
    close_delta: float = -0.01,
) -> np.ndarray:
    """Per-step stage ids (0..4) from EE speed + gripper heuristics.

    No object pose required. Thresholds default to percentiles of the episode.
    """
    speed = np.asarray(ee_speed, dtype=np.float32).reshape(-1)
    g = np.asarray(gripper_mean, dtype=np.float32).reshape(-1)
    dg = np.asarray(gripper_delta, dtype=np.float32).reshape(-1)
    T = speed.shape[0]
    if T == 0:
        return np.zeros((0,), dtype=np.int32)

    if speed_hi is None:
        speed_hi = float(np.percentile(speed, 60)) if T > 4 else float(speed.max() + 1e-6)
    if speed_lo is None:
        speed_lo = float(np.percentile(speed, 30)) if T > 4 else float(speed_hi * 0.5)

    stages = np.zeros((T,), dtype=np.int32)
    for t in range(T):
        moving = speed[t] >= speed_hi
        slow = speed[t] <= speed_lo
        open_g = g[t] >= grip_open
        closed_g = g[t] <= grip_close
        closing = dg[t] <= close_delta

        if open_g and moving:
            stages[t] = 0  # approach
        elif open_g and slow:
            stages[t] = 1  # align
        elif (not closed_g) and closing:
            stages[t] = 2  # contact
        elif closed_g and moving:
            stages[t] = 3  # manipulate
        elif closed_g and slow:
            stages[t] = 4  # settle
        elif open_g:
            stages[t] = 0 if moving else 1
        else:
            stages[t] = 3 if moving else 4
    return stages


def stage_feature_vector(
    data: Dict[str, np.ndarray],
    stages: np.ndarray,
    stage_id: int,
) -> np.ndarray:
    """Compact features for one stage: mean speed, grip, action L2, duration frac."""
    mask = stages == int(stage_id)
    T = int(stages.shape[0])
    if T == 0 or not np.any(mask):
        return np.zeros((6,), dtype=np.float32)

    speed = np.asarray(data["ee_speed"], dtype=np.float32)[mask]
    grip = np.asarray(data["gripper_mean"], dtype=np.float32)[mask]
    action = np.asarray(data["action"], dtype=np.float32)[mask]
    act_norm = np.linalg.norm(action, axis=-1)
    return np.asarray(
        [
            float(speed.mean()),
            float(speed.std() if speed.size > 1 else 0.0),
            float(grip.mean()),
            float(act_norm.mean()),
            float(mask.sum()) / float(T),
            float(np.argmax(mask) / max(T - 1, 1)),  # first onset progress
        ],
        dtype=np.float32,
    )


def success_stage_p90(
    success_episodes: Sequence[Dict[str, np.ndarray]],
) -> Dict[int, np.ndarray]:
    """Per-stage feature P90 over success set (used as deviation band)."""
    buckets: Dict[int, List[np.ndarray]] = {i: [] for i in range(len(STAGE_NAMES))}
    for ep in success_episodes:
        stages = label_stages(ep["ee_speed"], ep["gripper_mean"], ep["gripper_delta"])
        for sid in range(len(STAGE_NAMES)):
            buckets[sid].append(stage_feature_vector(ep, stages, sid))
    out: Dict[int, np.ndarray] = {}
    for sid, feats in buckets.items():
        if not feats:
            out[sid] = np.zeros((6,), dtype=np.float32)
            continue
        stacked = np.stack(feats, axis=0)
        out[sid] = np.percentile(stacked, 90, axis=0).astype(np.float32)
    return out


def first_deviant_stage(
    ep: Dict[str, np.ndarray],
    p90: Dict[int, np.ndarray],
    *,
    margin: float = 1.05,
) -> Tuple[int, str, np.ndarray]:
    """Earliest stage whose feature exceeds success P90 (elementwise any)."""
    stages = label_stages(ep["ee_speed"], ep["gripper_mean"], ep["gripper_delta"])
    # Walk stages in temporal order of first occurrence
    order: List[int] = []
    seen = set()
    for s in stages.tolist():
        if s not in seen:
            order.append(int(s))
            seen.add(int(s))
    for sid in order:
        feat = stage_feature_vector(ep, stages, sid)
        band = p90.get(sid, np.zeros_like(feat))
        # Compare speed/grip/action (first 4 dims); ignore duration for trigger
        if np.any(feat[:4] > band[:4] * margin + 1e-8):
            return sid, STAGE_NAMES[sid], feat
    # Fallback: last observed stage
    if order:
        sid = order[-1]
        return sid, STAGE_NAMES[sid], stage_feature_vector(ep, stages, sid)
    return 0, STAGE_NAMES[0], np.zeros((6,), dtype=np.float32)
