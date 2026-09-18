#!/usr/bin/env python3
"""Convert RoboTwin clean200 HDF5 replays to LeRobot v2.1 format.

Matches layout of robotwin2.0-fastwam-task-clean (RGB only, no depth/pcd):
  <out>/<task>/
    data/chunk-000/episode_XXXXXX.parquet
    videos/chunk-000/observation.images.cam_{high,left_wrist,right_wrist}/episode_XXXXXX.mp4
    meta/{info,episodes,episodes_stats,tasks}.jsonl|json

Semantics (aligned with FastWAM clean):
  observation.state[t] = joint_action[t]
  action[t]           = joint_action[t+1]   # drop last hdf5 frame

Usage:
  python scripts/convert_clean200_to_lerobot.py \\
    --src /mnt/data/oss/data/dataset/robotwin2.0-fastwam-task-clean200 \\
    --dst /root/data/robotwin2.0-clean200-lerobot \\
    --sync-oss /mnt/data/oss/data/dataset/robotwin2.0-clean200 \\
    --workers 8
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

SELECT5 = [
    "open_microwave",
    "hanging_mug",
    "turn_switch",
    "place_can_basket",
    "move_stapler_pad",
]

# LeRobot cam -> hdf5 cam (cam_high = head, matching Motus/FastWAM)
CAM_MAP = {
    "observation.images.cam_high": "head_camera",
    "observation.images.cam_left_wrist": "left_camera",
    "observation.images.cam_right_wrist": "right_camera",
}

MOTORS = [
    "left_waist",
    "left_shoulder",
    "left_elbow",
    "left_forearm_roll",
    "left_wrist_angle",
    "left_wrist_rotate",
    "left_gripper",
    "right_waist",
    "right_shoulder",
    "right_elbow",
    "right_forearm_roll",
    "right_wrist_angle",
    "right_wrist_rotate",
    "right_gripper",
]

FPS = 50
VIDEO_W, VIDEO_H = 640, 480
CHUNK_SIZE = 1000
SETTING = "demo_clean_200"


def _decode_rgb(buf: bytes) -> np.ndarray:
    arr = np.frombuffer(buf, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)  # BGR
    if img is None:
        return np.zeros((VIDEO_H, VIDEO_W, 3), dtype=np.uint8)
    return img


def _write_rgb_video(frames_bgr: list[np.ndarray], out_path: Path, fps: int = FPS) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (VIDEO_W, VIDEO_H))
    if not writer.isOpened():
        raise RuntimeError(f"failed to open VideoWriter: {out_path}")
    for fr in frames_bgr:
        if fr.shape[1] != VIDEO_W or fr.shape[0] != VIDEO_H:
            fr = cv2.resize(fr, (VIDEO_W, VIDEO_H), interpolation=cv2.INTER_LINEAR)
        writer.write(fr)
    writer.release()


def _load_instructions(instr_dir: Path, ep_idx: int, task: str) -> list[str]:
    for name in (f"episode{ep_idx}.json", f"episode_{ep_idx}.json"):
        p = instr_dir / name
        if p.exists():
            data = json.loads(p.read_text())
            instr = data.get("seen") or data.get("instructions") or []
            if instr:
                return list(instr)
    return [f"Complete the {task.replace('_', ' ')} task"]


def _scalar_stats(values: np.ndarray) -> dict:
    values = values.astype(np.float64).reshape(-1)
    return {
        "min": [float(values.min())],
        "max": [float(values.max())],
        "mean": [float(values.mean())],
        "std": [float(values.std())],
        "count": [int(values.size)],
    }


def _vector_stats(values: np.ndarray) -> dict:
    """values: (T, D) -> per-dim stats as lists of length D."""
    values = values.astype(np.float64)
    return {
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
        "mean": values.mean(axis=0).tolist(),
        "std": values.std(axis=0).tolist(),
        "count": [int(values.shape[0])],
    }


def _image_stats_from_frames(frames_bgr: list[np.ndarray], max_samples: int = 100) -> dict:
    """Sample frames and compute channel-wise stats in [0,1], shape (3,1,1)."""
    n = len(frames_bgr)
    if n == 0:
        z = [[[0.0]], [[0.0]], [[0.0]]]
        return {"min": z, "max": z, "mean": z, "std": z, "count": [0]}
    idx = np.round(np.linspace(0, n - 1, min(max_samples, n))).astype(int)
    # stack as (S, C, H, W) RGB float
    imgs = []
    for i in idx:
        fr = frames_bgr[i]
        if fr.shape[1] != VIDEO_W or fr.shape[0] != VIDEO_H:
            fr = cv2.resize(fr, (VIDEO_W, VIDEO_H), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
        # downsample for speed like lerobot
        rgb = rgb[::4, ::4, :]
        imgs.append(rgb.transpose(2, 0, 1))  # C,H,W
    arr = np.stack(imgs, axis=0)  # S,C,H,W
    return {
        "min": arr.min(axis=(0, 2, 3)).reshape(3, 1, 1).tolist(),
        "max": arr.max(axis=(0, 2, 3)).reshape(3, 1, 1).tolist(),
        "mean": arr.mean(axis=(0, 2, 3)).reshape(3, 1, 1).tolist(),
        "std": arr.std(axis=(0, 2, 3)).reshape(3, 1, 1).tolist(),
        "count": [int(len(idx))],
    }


def _convert_one_episode(args: tuple) -> dict[str, Any]:
    (
        task,
        ep_idx,
        h5_path,
        out_task_dir,
        global_index_base,
        instr_dir,
    ) = args

    h5_path = Path(h5_path)
    out_task_dir = Path(out_task_dir)
    data_dir = out_task_dir / "data" / "chunk-000"
    data_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(h5_path, "r") as f:
        joint = f["joint_action/vector"][:].astype(np.float32)  # (T, 14)
        T = int(joint.shape[0])
        if T < 2:
            raise RuntimeError(f"{h5_path} has T={T}, need >=2")

        n = T - 1
        state = joint[:n]
        action = joint[1 : n + 1]

        rgb_seqs = {}
        for video_key, cam in CAM_MAP.items():
            bufs = f[f"observation/{cam}/rgb"][:n]
            frames = [_decode_rgb(b) for b in bufs]
            rgb_seqs[video_key] = frames

    for video_key, frames in rgb_seqs.items():
        vpath = (
            out_task_dir
            / "videos"
            / "chunk-000"
            / video_key
            / f"episode_{ep_idx:06d}.mp4"
        )
        _write_rgb_video(frames, vpath)

    timestamps = np.arange(n, dtype=np.float32) / float(FPS)
    frame_index = np.arange(n, dtype=np.int64)
    episode_index = np.full(n, ep_idx, dtype=np.int64)
    index = global_index_base + np.arange(n, dtype=np.int64)
    task_index = np.zeros(n, dtype=np.int64)

    def _as_list_float32(x: np.ndarray) -> pa.Array:
        return pa.FixedSizeListArray.from_arrays(
            pa.array(x.reshape(-1), type=pa.float32()), x.shape[1]
        )

    table = pa.table(
        {
            "observation.state": _as_list_float32(state),
            "action": _as_list_float32(action),
            "timestamp": pa.array(timestamps, type=pa.float32()),
            "frame_index": pa.array(frame_index, type=pa.int64()),
            "episode_index": pa.array(episode_index, type=pa.int64()),
            "index": pa.array(index, type=pa.int64()),
            "task_index": pa.array(task_index, type=pa.int64()),
        }
    )
    pq_path = data_dir / f"episode_{ep_idx:06d}.parquet"
    pq.write_table(table, pq_path, compression="zstd")

    instructions = _load_instructions(Path(instr_dir), ep_idx, task)

    stats = {
        "observation.state": _vector_stats(state),
        "action": _vector_stats(action),
        "timestamp": _scalar_stats(timestamps),
        "frame_index": _scalar_stats(frame_index.astype(np.float64)),
        "episode_index": _scalar_stats(episode_index.astype(np.float64)),
        "index": _scalar_stats(index.astype(np.float64)),
        "task_index": _scalar_stats(task_index.astype(np.float64)),
    }
    for video_key, frames in rgb_seqs.items():
        stats[video_key] = _image_stats_from_frames(frames)

    return {
        "episode_index": ep_idx,
        "length": n,
        "tasks": instructions,
        "parquet": str(pq_path),
        "stats": stats,
    }


def _video_feature(h: int, w: int) -> dict:
    return {
        "dtype": "video",
        "shape": [h, w, 3],
        "names": ["height", "width", "rgb"],
        "info": {
            "video.height": h,
            "video.width": w,
            "video.codec": "mp4v",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": FPS,
            "video.channels": 3,
            "has_audio": False,
        },
    }


def write_task_meta(out_task_dir: Path, episode_metas: list[dict]) -> None:
    meta_dir = out_task_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    task_to_idx: dict[str, int] = {}
    for ep in episode_metas:
        for t in ep["tasks"]:
            if t not in task_to_idx:
                task_to_idx[t] = len(task_to_idx)

    with open(meta_dir / "tasks.jsonl", "w", encoding="utf-8") as f:
        for task, idx in sorted(task_to_idx.items(), key=lambda x: x[1]):
            f.write(json.dumps({"task_index": idx, "task": task}, ensure_ascii=False) + "\n")

    # Rewrite parquet task_index to first instruction of each episode
    for ep in episode_metas:
        ep_idx = ep["episode_index"]
        pq_path = out_task_dir / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet"
        table = pq.read_table(pq_path)
        first_task = ep["tasks"][0]
        ti = task_to_idx[first_task]
        n = table.num_rows
        arrays, names = [], []
        for name in table.column_names:
            names.append(name)
            if name == "task_index":
                arrays.append(pa.array([ti] * n, type=pa.int64()))
            else:
                arrays.append(table[name])
        pq.write_table(pa.table(dict(zip(names, arrays))), pq_path, compression="zstd")
        # update stats task_index
        ep["stats"]["task_index"] = {
            "min": [float(ti)],
            "max": [float(ti)],
            "mean": [float(ti)],
            "std": [0.0],
            "count": [n],
        }

    total_frames = 0
    with open(meta_dir / "episodes.jsonl", "w", encoding="utf-8") as f:
        for ep in sorted(episode_metas, key=lambda x: x["episode_index"]):
            task_indices = [task_to_idx[t] for t in ep["tasks"]]
            total_frames += ep["length"]
            f.write(
                json.dumps(
                    {
                        "episode_index": ep["episode_index"],
                        "tasks": ep["tasks"],
                        "task_indices": task_indices,
                        "length": ep["length"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    with open(meta_dir / "episodes_stats.jsonl", "w", encoding="utf-8") as f:
        for ep in sorted(episode_metas, key=lambda x: x["episode_index"]):
            f.write(
                json.dumps(
                    {
                        "episode_index": ep["episode_index"],
                        "stats": ep["stats"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    n_eps = len(episode_metas)
    info = {
        "codebase_version": "v2.1",
        "robot_type": "aloha",
        "total_episodes": n_eps,
        "total_frames": total_frames,
        "total_tasks": len(task_to_idx),
        "total_videos": n_eps * 3,
        "total_chunks": 1,
        "chunks_size": CHUNK_SIZE,
        "fps": FPS,
        "splits": {"train": f"0:{n_eps}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.state": {
                "dtype": "float32",
                "shape": [14],
                "names": [MOTORS],
            },
            "action": {
                "dtype": "float32",
                "shape": [14],
                "names": [MOTORS],
            },
            "observation.images.cam_high": _video_feature(VIDEO_H, VIDEO_W),
            "observation.images.cam_left_wrist": _video_feature(VIDEO_H, VIDEO_W),
            "observation.images.cam_right_wrist": _video_feature(VIDEO_H, VIDEO_W),
            "timestamp": {"dtype": "float32", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
        },
    }
    (meta_dir / "info.json").write_text(json.dumps(info, indent=4) + "\n")


def convert_task(
    task: str,
    src_root: Path,
    dst_root: Path,
    workers: int,
    max_episodes: int | None = None,
    setting: str = SETTING,
) -> None:
    h5_dir = src_root / task / setting / "data"
    instr_dir = src_root / task / setting / "instructions"
    if not h5_dir.exists():
        raise FileNotFoundError(h5_dir)

    files = sorted(
        h5_dir.glob("episode*.hdf5"),
        key=lambda p: int(p.stem.replace("episode", "")),
    )
    if max_episodes is not None:
        files = files[:max_episodes]

    out_task_dir = dst_root / task
    if out_task_dir.exists():
        shutil.rmtree(out_task_dir)
    out_task_dir.mkdir(parents=True, exist_ok=True)

    lengths = []
    for fp in files:
        with h5py.File(fp, "r") as f:
            lengths.append(int(f["joint_action/vector"].shape[0]) - 1)
    bases = [0]
    for L in lengths[:-1]:
        bases.append(bases[-1] + L)

    jobs = []
    for fp, base in zip(files, bases):
        ep_idx = int(fp.stem.replace("episode", ""))
        jobs.append((task, ep_idx, str(fp), str(out_task_dir), int(base), str(instr_dir)))

    episode_metas: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_convert_one_episode, job): job[1] for job in jobs}
        for fut in tqdm(as_completed(futs), total=len(futs), desc=task):
            episode_metas.append(fut.result())

    write_task_meta(out_task_dir, episode_metas)
    print(f"[done] {task}: {len(episode_metas)} episodes -> {out_task_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src",
        type=Path,
        default=Path("/mnt/data/oss/data/dataset/robotwin2.0-fastwam-task-clean200"),
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path("/root/data/robotwin2.0-clean200-lerobot"),
    )
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--setting", type=str, default=SETTING)
    parser.add_argument(
        "--sync-oss",
        type=Path,
        default=None,
        help="If set, copy each finished task here (replacing existing)",
    )
    args = parser.parse_args()

    tasks = args.tasks or SELECT5
    args.dst.mkdir(parents=True, exist_ok=True)

    for task in tasks:
        convert_task(
            task=task,
            src_root=args.src,
            dst_root=args.dst,
            workers=args.workers,
            max_episodes=args.max_episodes,
            setting=args.setting,
        )
        if args.sync_oss is not None:
            oss_task = args.sync_oss / task
            args.sync_oss.mkdir(parents=True, exist_ok=True)
            if oss_task.exists():
                shutil.rmtree(oss_task)
            print(f"[sync] {args.dst / task} -> {oss_task}")
            shutil.copytree(args.dst / task, oss_task)
            shutil.rmtree(args.dst / task)
            print(f"[cleanup] removed local {args.dst / task}")


if __name__ == "__main__":
    main()
