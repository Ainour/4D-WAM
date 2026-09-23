"""Action deviation curves + spatial/process separability helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from fastwam.diagnostics.traj_dump import list_traj_episodes, load_episode


def resample_to_progress(arr: np.ndarray, n_bins: int = 50) -> np.ndarray:
    """Resample [T, ...] to fixed progress bins in [0, 1]."""
    x = np.asarray(arr)
    if x.ndim == 1:
        x = x[:, None]
        squeeze = True
    else:
        squeeze = False
    T = x.shape[0]
    if T == 0:
        out = np.zeros((n_bins,) + x.shape[1:], dtype=np.float32)
        return out[:, 0] if squeeze else out
    if T == 1:
        out = np.repeat(x[:1], n_bins, axis=0)
        return out[:, 0] if squeeze else out
    src = np.linspace(0.0, 1.0, T)
    dst = np.linspace(0.0, 1.0, n_bins)
    out = np.zeros((n_bins,) + x.shape[1:], dtype=np.float32)
    for j in range(x.shape[1] if x.ndim == 2 else 1):
        col = x[:, j] if x.ndim == 2 else x.reshape(T)
        out[:, j] = np.interp(dst, src, col.astype(np.float64)).astype(np.float32)
    if x.ndim > 2:
        # flatten extra dims
        flat = x.reshape(T, -1)
        out_flat = np.zeros((n_bins, flat.shape[1]), dtype=np.float32)
        for j in range(flat.shape[1]):
            out_flat[:, j] = np.interp(dst, src, flat[:, j].astype(np.float64)).astype(np.float32)
        out = out_flat.reshape((n_bins,) + x.shape[1:])
    return out[:, 0] if squeeze else out


def success_action_band(
    success_eps: Sequence[Dict[str, Any]],
    n_bins: int = 50,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean / p10 / p90 action trajectory over success episodes (progress-aligned)."""
    mats = []
    for ep in success_eps:
        mats.append(resample_to_progress(ep["action"], n_bins=n_bins))
    if not mats:
        z = np.zeros((n_bins, 1), dtype=np.float32)
        return z, z, z
    stacked = np.stack(mats, axis=0)  # [N, B, D]
    mean = stacked.mean(axis=0)
    p10 = np.percentile(stacked, 10, axis=0).astype(np.float32)
    p90 = np.percentile(stacked, 90, axis=0).astype(np.float32)
    return mean.astype(np.float32), p10, p90


def action_deviation_curve(
    ep: Dict[str, Any],
    mean_action: np.ndarray,
    n_bins: int = 50,
) -> np.ndarray:
    act = resample_to_progress(ep["action"], n_bins=n_bins)
    d = act.shape[-1]
    mu = mean_action
    if mu.shape[-1] != d:
        d2 = min(d, mu.shape[-1])
        act = act[..., :d2]
        mu = mu[..., :d2]
    return np.linalg.norm(act - mu, axis=-1).astype(np.float32)


def process_feature_vector(ep: Dict[str, Any], n_bins: int = 20) -> np.ndarray:
    """Geometry/process features for linear probe (no model spatial tokens needed)."""
    speed = resample_to_progress(ep["ee_speed"], n_bins=n_bins)
    grip = resample_to_progress(ep["gripper_mean"], n_bins=n_bins)
    ee = resample_to_progress(ep["ee_mid_xyz"], n_bins=n_bins)
    act = resample_to_progress(ep["action"], n_bins=n_bins)
    act_n = np.linalg.norm(act, axis=-1)
    parts = [
        speed.reshape(-1),
        grip.reshape(-1),
        ee.reshape(-1),
        act_n.reshape(-1),
        np.asarray([float(ep["action"].shape[0])], dtype=np.float32),
    ]
    return np.concatenate(parts, axis=0).astype(np.float32)


def load_spatial_attn_features(ep: Dict[str, Any]) -> Optional[np.ndarray]:
    """If traj linked attn numeric dumps, summarize A→S / A→V masses."""
    dirs = ep.get("attn_dump_dir")
    if dirs is None:
        return None
    paths = [str(x) for x in np.asarray(dirs).tolist() if str(x)]
    # unique preserve order
    seen = set()
    uniq = []
    for p in paths:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    feats: List[np.ndarray] = []
    for d in uniq:
        numeric = Path(d) / "numeric"
        if not numeric.is_dir():
            # labeled dirs end with _success/_fail
            if not Path(d).is_dir():
                continue
            numeric = Path(d) / "numeric"
        if not numeric.is_dir():
            continue
        for npz_path in sorted(numeric.glob("*_action_to_key.npz")):
            try:
                z = np.load(npz_path, allow_pickle=True)
            except Exception:
                continue
            vec = []
            for key in ("action_to_spatial_mass", "action_to_video_mass", "action_to_spatial_mean", "action_to_video_mean"):
                if key in z.files:
                    arr = np.asarray(z[key], dtype=np.float32).reshape(-1)
                    vec.append(arr.mean())
                    vec.append(arr.std() if arr.size > 1 else 0.0)
                    # entropy of mean profile if present
                    if key.endswith("_mean") and arr.size > 1:
                        p = arr - arr.min()
                        p = p / (p.sum() + 1e-8)
                        ent = float(-(p * np.log(p + 1e-8)).sum())
                        vec.append(ent)
            if "modality_mass_mean" in z.files:
                vec.extend(np.asarray(z["modality_mass_mean"], dtype=np.float32).reshape(-1).tolist())
            if vec:
                feats.append(np.asarray(vec, dtype=np.float32))
    if not feats:
        return None
    # pad to max len
    m = max(f.size for f in feats)
    stacked = np.stack([np.pad(f, (0, m - f.size)) for f in feats], axis=0)
    return stacked.mean(axis=0).astype(np.float32)


def episode_feature(ep: Dict[str, Any], prefer_spatial: bool = True) -> np.ndarray:
    spat = load_spatial_attn_features(ep) if prefer_spatial else None
    proc = process_feature_vector(ep)
    if spat is None:
        return proc
    return np.concatenate([proc, spat], axis=0).astype(np.float32)


def _fit_ridge(x: np.ndarray, y: np.ndarray, l2: float = 1e-2) -> np.ndarray:
    """Binary labels in {0,1}; returns weights including bias as last dim."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n, d = x.shape
    xb = np.concatenate([x, np.ones((n, 1))], axis=1)
    xtx = xb.T @ xb + l2 * np.eye(d + 1)
    xty = xb.T @ y
    return np.linalg.solve(xtx, xty)


def _auc_score(scores: np.ndarray, y: np.ndarray) -> float:
    y = np.asarray(y).astype(np.int32)
    scores = np.asarray(scores, dtype=np.float64)
    pos = scores[y == 1]
    neg = scores[y == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    # Mann–Whitney
    correct = 0.0
    for p in pos:
        correct += float((p > neg).sum()) + 0.5 * float((p == neg).sum())
    return correct / float(pos.size * neg.size)


def linear_probe_separability(
    episodes: Sequence[Dict[str, Any]],
    prefer_spatial: bool = True,
) -> Dict[str, Any]:
    """Leave-one-out-ish ridge probe: can process(+spatial) features predict success?"""
    xs = []
    ys = []
    for ep in episodes:
        xs.append(episode_feature(ep, prefer_spatial=prefer_spatial))
        ys.append(1.0 if ep.get("_success") else 0.0)
    if len(xs) < 4:
        return {"n": len(xs), "auc": float("nan"), "acc": float("nan"), "note": "too_few"}

    # pad
    m = max(x.size for x in xs)
    X = np.stack([np.pad(x, (0, m - x.size)) for x in xs], axis=0)
    # standardize
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-6
    Xn = (X - mu) / sd
    y = np.asarray(ys, dtype=np.float64)

    # LOO
    scores = np.zeros((len(xs),), dtype=np.float64)
    for i in range(len(xs)):
        mask = np.ones(len(xs), dtype=bool)
        mask[i] = False
        w = _fit_ridge(Xn[mask], y[mask])
        xb = np.concatenate([Xn[i], [1.0]])
        scores[i] = float(xb @ w)

    pred = (scores >= 0.5).astype(np.float64)
    acc = float((pred == y).mean())
    auc = _auc_score(scores, y)
    return {
        "n": int(len(xs)),
        "n_succ": int((y == 1).sum()),
        "n_fail": int((y == 0).sum()),
        "auc": float(auc),
        "acc": float(acc),
        "feat_dim": int(m),
        "prefer_spatial": bool(prefer_spatial),
    }


def load_task_episodes(root: Path, task: str) -> List[Dict[str, Any]]:
    return [load_episode(p) for p in list_traj_episodes(root, task=task)]


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
