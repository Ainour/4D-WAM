"""
Convert RoboTwin HDF5 data (from hanging_mug_ex) to FastWAM parquet format.

Usage:
    python script/convert_hanging_mug_ex.py \
        --input /path/to/RoboTwin/data/hanging_mug_ex/episode*.hdf5 \
        --output /path/to/output/ \
        [--prefix hanging_mug_ex]

Each HDF5 episode is converted to one parquet chunk.
The parquet schema follows the existing FastWAM robotwin format, with extra
columns for depth, pointcloud, and object_poses.

Existing parquet schema (unchanged columns):
    observation.state : float32[14]   -- joint positions (left 7 + right 7)
    action           : float32[14]   -- joint deltas (state[t+1] - state[t])
    timestamp        : float32
    frame_index      : int64
    episode_index    : int64
    index            : int64
    task_index       : int64

New extra columns (all optional, may be absent if not recorded):
    observation.depth_head        : uint16[H, W]
    observation.depth_wrist_left   : uint16[H, W]
    observation.depth_wrist_right : uint16[H, W]
    observation.pointcloud_head    : list[list[float32]]
    observation.mesh_segmentation  : uint8[H, W]
    observation.actor_segmentation : uint8[H, W]
    object_poses.mug.position     : list[float32[3]]
    object_poses.mug.quaternion    : list[float32[4]]
    object_poses.rack.position    : list[float32[3]]
    object_poses.rack.quaternion   : list[float32[4]]
"""

import os
import sys
import argparse
import glob
import pickle
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent.parent))


def read_hdf5_episode(hdf5_path):
    """Read one HDF5 episode into a flat dict keyed by frame index."""
    frames = []
    with h5py.File(hdf5_path, "r") as f:

        def visit_items(name, obj):
            if isinstance(obj, h5py.Dataset):
                return name
            return None

        all_keys = []
        f.visititems(lambda n, o: all_keys.append(n) if isinstance(o, h5py.Dataset) else None)

        if not all_keys:
            return []

        # Detect number of frames from the first dataset with shape[0]
        lens = {}
        for k in all_keys:
            shape = f[k].shape
            if len(shape) > 0:
                lenses[k] = shape[0]
        T = max(lenses.values()) if lenses else 0

        for t in range(T):
            frame = {}
            for k in all_keys:
                try:
                    val = f[k][t]
                    if isinstance(val, bytes):
                        val = val.decode()
                    frame[k] = val
                except Exception:
                    frame[k] = None
            frames.append(frame)

    return frames


def build_parquet_rows(frames, episode_idx, task_index=0):
    """Convert flat frame dicts to FastWAM parquet rows."""
    rows = []
    for frame_idx, frame in enumerate(frames):
        # ── Standard columns ──────────────────────────────────────────
        state = frame.get("joint_action/vector")
        if state is None:
            state = np.zeros(14, dtype=np.float32)
        state = np.asarray(state, dtype=np.float32)

        rows.append({
            "observation.state": state,
            "action": np.zeros(14, dtype=np.float32),  # filled below
            "timestamp": np.float32(frame.get("timestamp", frame_idx / 30.0)),
            "frame_index": np.int64(frame_idx),
            "episode_index": np.int64(episode_idx),
            "index": np.int64(episode_idx * 10000 + frame_idx),
            "task_index": np.int64(task_index),
        })

    # Compute action = state[t+1] - state[t] for each row
    for i in range(len(rows) - 1):
        rows[i]["action"][:] = rows[i + 1]["observation.state"] - rows[i]["observation.state"]

    # ── Extra columns (optional) ───────────────────────────────────────
    extra_keys = [
        "observation/head_camera/depth",
        "observation/wrist_camera/depth",
        "observation/head_camera/pointcloud",
        "observation/head_camera/mesh_segmentation",
        "observation/head_camera/actor_segmentation",
    ]
    for ek in extra_keys:
        col_name = ek.replace("/", ".")
        has_data = any(frames[i].get(ek) is not None for i in range(len(frames)))
        if has_data:
            for i, frame in enumerate(frames):
                val = frame.get(ek)
                if val is not None:
                    val = np.asarray(val)
                rows[i][col_name] = val

    # object_poses
    for obj in ["mug", "rack"]:
        for attr in ["position", "quaternion"]:
            col_name = f"object_poses.{obj}.{attr}"
            has_data = any(
                frames[i].get(f"object_poses/{obj}/{attr}") is not None
                for i in range(len(frames))
            )
            if has_data:
                for i, frame in enumerate(frames):
                    val = frame.get(f"object_poses/{obj}/{attr}")
                    rows[i][col_name] = np.asarray(val) if val is not None else None

    return rows


def convert(
    input_pattern: str,
    output_dir: str,
    prefix: str = "hanging_mug_ex",
    max_episodes_per_chunk: int = 500,
    task_index: int = 0,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    hdf5_files = sorted(glob.glob(input_pattern))
    print(f"Found {len(hdf5_files)} HDF5 files matching: {input_pattern}")

    all_rows = []
    chunk_idx = 0
    global_ep_idx = 0

    for ep_idx, hdf5_path in enumerate(hdf5_files):
        print(f"[{ep_idx+1}/{len(hdf5_files)}] Processing {hdf5_path} ...")
        frames = read_hdf5_episode(hdf5_path)
        if not frames:
            print(f"  WARNING: empty episode, skipping.")
            continue

        rows = build_parquet_rows(frames, episode_idx=global_ep_idx, task_index=task_index)
        all_rows.extend(rows)
        global_ep_idx += 1

        # Flush to disk when chunk is full
        if len(all_rows) >= max_episodes_per_chunk * 200:  # ~200 frames/episode estimate
            chunk_path = output_dir / f"chunk-{chunk_idx:03d}.parquet"
            df = pd.DataFrame(all_rows)
            pq.write_table(
                pa.Table.from_pandas(df, preserve_index=False),
                chunk_path,
                compression="zstd",
            )
            print(f"  Wrote {chunk_path} ({len(all_rows)} rows)")
            all_rows = []
            chunk_idx += 1

    # Flush remaining
    if all_rows:
        chunk_path = output_dir / f"chunk-{chunk_idx:03d}.parquet"
        df = pd.DataFrame(all_rows)
        pq.write_table(
            pa.Table.from_pandas(df, preserve_index=False),
            chunk_path,
            compression="zstd",
        )
        print(f"  Wrote {chunk_path} ({len(all_rows)} rows)")

    print(f"\nDone. Converted {global_ep_idx} episodes to {chunk_idx+1} parquet chunks in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Convert RoboTwin HDF5 to FastWAM parquet")
    parser.add_argument("--input", type=str, required=True,
                        help="Glob pattern for input HDF5 files, e.g. '/path/to/episode*.hdf5'")
    parser.add_argument("--output", type=str, required=True,
                        help="Output directory for parquet chunks")
    parser.add_argument("--prefix", type=str, default="hanging_mug_ex",
                        help="Dataset prefix name")
    parser.add_argument("--max-episodes-per-chunk", type=int, default=500)
    parser.add_argument("--task-index", type=int, default=0)
    args = parser.parse_args()
    convert(
        input_pattern=args.input,
        output_dir=args.output,
        prefix=args.prefix,
        max_episodes_per_chunk=args.max_episodes_per_chunk,
        task_index=args.task_index,
    )


if __name__ == "__main__":
    main()
