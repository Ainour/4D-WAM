#!/usr/bin/env python3
"""Split merged RoboTwin 2.0 FastWAM LeRobot dataset into per-task datasets.

Source layout (merged, 27500 episodes = 50 tasks x 550):
    robotwin2.0-fastwam/robotwin2.0/{data,meta,videos}

Output layout (same as robotwin2.0-fastwam-select/<task>):
    robotwin2.0-fastwam-task/<task_name>/{data,meta,videos}

Episode ranges follow alphabetical RoboTwin env task names (verified against
hanging_mug / move_stapler_pad / open_microwave / place_can_basket / turn_switch
in robotwin2.0-fastwam-select).

Example:
    python scripts/split_robotwin_by_task.py \\
        --src /mnt/data/oss/data/dataset/robotwin2.0-fastwam/robotwin2.0 \\
        --dst /mnt/data/oss/data/dataset/robotwin2.0-fastwam-task \\
        --tasks hanging_mug \\
        --workers 16
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

EPISODES_PER_TASK = 550
CHUNK_SIZE = 1000
VIDEO_KEYS = [
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
]

# Alphabetical RoboTwin 2.0 task names (envs/*.py excluding helpers / hanging_mug_ex).
# Order matches episode blocks in the merged FastWAM release.
TASK_NAMES = [
    "adjust_bottle",
    "beat_block_hammer",
    "blocks_ranking_rgb",
    "blocks_ranking_size",
    "click_alarmclock",
    "click_bell",
    "dump_bin_bigbin",
    "grab_roller",
    "handover_block",
    "handover_mic",
    "hanging_mug",
    "lift_pot",
    "move_can_pot",
    "move_pillbottle_pad",
    "move_playingcard_away",
    "move_stapler_pad",
    "open_laptop",
    "open_microwave",
    "pick_diverse_bottles",
    "pick_dual_bottles",
    "place_a2b_left",
    "place_a2b_right",
    "place_bread_basket",
    "place_bread_skillet",
    "place_burger_fries",
    "place_can_basket",
    "place_cans_plasticbox",
    "place_container_plate",
    "place_dual_shoes",
    "place_empty_cup",
    "place_fan",
    "place_mouse_pad",
    "place_object_basket",
    "place_object_scale",
    "place_object_stand",
    "place_phone_stand",
    "place_shoe",
    "press_stapler",
    "put_bottles_dustbin",
    "put_object_cabinet",
    "rotate_qrcode",
    "scan_object",
    "shake_bottle",
    "shake_bottle_horizontally",
    "stack_blocks_three",
    "stack_blocks_two",
    "stack_bowls_three",
    "stack_bowls_two",
    "stamp_seal",
    "turn_switch",
]


def episode_chunk(episode_index: int, chunks_size: int = CHUNK_SIZE) -> int:
    return episode_index // chunks_size


def src_paths(src: Path, old_ep: int) -> tuple[Path, list[Path]]:
    chunk = episode_chunk(old_ep)
    data = src / "data" / f"chunk-{chunk:03d}" / f"episode_{old_ep:06d}.parquet"
    videos = [
        src / "videos" / f"chunk-{chunk:03d}" / key / f"episode_{old_ep:06d}.mp4"
        for key in VIDEO_KEYS
    ]
    return data, videos


def dst_paths(dst: Path, new_ep: int) -> tuple[Path, list[Path]]:
    chunk = episode_chunk(new_ep)
    data = dst / "data" / f"chunk-{chunk:03d}" / f"episode_{new_ep:06d}.parquet"
    videos = [
        dst / "videos" / f"chunk-{chunk:03d}" / key / f"episode_{new_ep:06d}.mp4"
        for key in VIDEO_KEYS
    ]
    return data, videos


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def scalar_stats(values: np.ndarray) -> dict:
    values = values.astype(np.float64).reshape(-1)
    return {
        "min": [float(values.min())],
        "max": [float(values.max())],
        "mean": [float(values.mean())],
        "std": [float(values.std())],
        "count": [int(values.size)],
    }


def rewrite_parquet(
    src_parquet: Path,
    dst_parquet: Path,
    new_episode_index: int,
    old_idx_to_text: dict[int, str],
    text_to_new_idx: dict[str, int],
) -> np.ndarray:
    table = pq.read_table(src_parquet)
    n = table.num_rows

    old_task = np.asarray(table["task_index"].to_pylist(), dtype=np.int64)
    new_task = np.empty(n, dtype=np.int64)
    for i, old_idx in enumerate(old_task):
        text = old_idx_to_text[int(old_idx)]
        new_task[i] = text_to_new_idx[text]

    arrays = []
    names = []
    for name in table.column_names:
        col = table[name]
        if name == "episode_index":
            arrays.append(pa.array(np.full(n, new_episode_index, dtype=np.int64)))
        elif name == "task_index":
            arrays.append(pa.array(new_task))
        else:
            arrays.append(col)
        names.append(name)

    out = pa.Table.from_arrays(arrays, names=names)
    dst_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(out, dst_parquet)
    return new_task


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return
    tmp = dst.with_suffix(dst.suffix + ".partial")
    shutil.copy2(src, tmp)
    tmp.replace(dst)


def process_episode(
    src_root: Path,
    dst_root: Path,
    old_ep: int,
    new_ep: int,
    old_idx_to_text: dict[int, str],
    text_to_new_idx: dict[str, int],
    src_stats: dict,
) -> dict:
    src_data, src_videos = src_paths(src_root, old_ep)
    dst_data, dst_videos = dst_paths(dst_root, new_ep)

    if not src_data.exists():
        raise FileNotFoundError(src_data)
    for vp in src_videos:
        if not vp.exists():
            raise FileNotFoundError(vp)

    new_task_arr = rewrite_parquet(
        src_data, dst_data, new_ep, old_idx_to_text, text_to_new_idx
    )
    for s, d in zip(src_videos, dst_videos):
        copy_file(s, d)

    stats = json.loads(json.dumps(src_stats))  # deep copy
    stats["episode_index"] = new_ep
    stats["stats"]["episode_index"] = scalar_stats(np.full(len(new_task_arr), new_ep))
    stats["stats"]["task_index"] = scalar_stats(new_task_arr)
    return stats


def build_task_maps(episodes: list[dict]) -> tuple[list[dict], dict[str, int], list[dict]]:
    """Build local tasks.jsonl + text -> new_task_index map.

    Tasks are assigned incremental indices in order of first appearance across
    episodes (same behavior as robotwin2.0-fastwam-select).
    """
    text_to_new: dict[str, int] = {}
    tasks_rows: list[dict] = []
    new_episodes: list[dict] = []

    for new_ep, ep in enumerate(episodes):
        task_indices = []
        for task_text in ep["tasks"]:
            if task_text not in text_to_new:
                new_idx = len(text_to_new)
                text_to_new[task_text] = new_idx
                tasks_rows.append({"task_index": new_idx, "task": task_text})
            task_indices.append(text_to_new[task_text])

        new_episodes.append(
            {
                "episode_index": new_ep,
                "tasks": list(ep["tasks"]),
                "task_indices": task_indices,
                "length": ep["length"],
            }
        )

    return new_episodes, text_to_new, tasks_rows


def split_one_task(
    src_root: Path,
    dst_root: Path,
    task_name: str,
    task_id: int,
    src_episodes: list[dict],
    src_stats: list[dict],
    old_idx_to_text: dict[int, str],
    src_info: dict,
    workers: int,
    overwrite: bool,
) -> None:
    start = task_id * EPISODES_PER_TASK
    end = start + EPISODES_PER_TASK
    out_dir = dst_root / task_name

    marker = out_dir / "meta" / "info.json"
    if marker.exists() and not overwrite:
        print(f"[skip] {task_name}: already exists ({marker})")
        return

    print(f"[start] {task_name}: source episodes [{start}, {end})")
    if out_dir.exists() and overwrite:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ep_slice = src_episodes[start:end]
    stats_slice = src_stats[start:end]
    if len(ep_slice) != EPISODES_PER_TASK:
        raise RuntimeError(f"{task_name}: expected {EPISODES_PER_TASK} episodes, got {len(ep_slice)}")

    new_episodes, text_to_new, tasks_rows = build_task_maps(ep_slice)

    new_stats_rows: list[dict | None] = [None] * EPISODES_PER_TASK

    def _job(i: int):
        old_ep = start + i
        return i, process_episode(
            src_root=src_root,
            dst_root=out_dir,
            old_ep=old_ep,
            new_ep=i,
            old_idx_to_text=old_idx_to_text,
            text_to_new_idx=text_to_new,
            src_stats=stats_slice[i],
        )

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_job, i) for i in range(EPISODES_PER_TASK)]
        for fut in tqdm(as_completed(futs), total=len(futs), desc=task_name, leave=True):
            i, stats_row = fut.result()
            new_stats_rows[i] = stats_row

    assert all(r is not None for r in new_stats_rows)

    total_frames = sum(ep["length"] for ep in new_episodes)
    info = json.loads(json.dumps(src_info))
    info["total_episodes"] = EPISODES_PER_TASK
    info["total_frames"] = total_frames
    info["total_tasks"] = len(tasks_rows)
    info["total_videos"] = EPISODES_PER_TASK * len(VIDEO_KEYS)
    info["total_chunks"] = int(math.ceil(EPISODES_PER_TASK / info.get("chunks_size", CHUNK_SIZE)))
    info["splits"] = {"train": f"0:{EPISODES_PER_TASK}"}

    meta_dir = out_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(meta_dir / "episodes.jsonl", new_episodes)
    write_jsonl(meta_dir / "episodes_stats.jsonl", new_stats_rows)  # type: ignore[arg-type]
    write_jsonl(meta_dir / "tasks.jsonl", tasks_rows)
    (meta_dir / "info.json").write_text(json.dumps(info, indent=4) + "\n", encoding="utf-8")
    print(
        f"[done] {task_name}: episodes={EPISODES_PER_TASK} frames={total_frames} "
        f"tasks={len(tasks_rows)} -> {out_dir}"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--src",
        type=Path,
        default=Path("/mnt/data/oss/data/dataset/robotwin2.0-fastwam/robotwin2.0"),
    )
    p.add_argument(
        "--dst",
        type=Path,
        default=Path("/mnt/data/oss/data/dataset/robotwin2.0-fastwam-task"),
    )
    p.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        help="Subset of task names to export (default: all 50).",
    )
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    src_root: Path = args.src
    dst_root: Path = args.dst

    if len(TASK_NAMES) != 50:
        raise RuntimeError(f"Expected 50 task names, got {len(TASK_NAMES)}")

    info = json.loads((src_root / "meta" / "info.json").read_text(encoding="utf-8"))
    if info["total_episodes"] != len(TASK_NAMES) * EPISODES_PER_TASK:
        raise RuntimeError(
            f"Unexpected total_episodes={info['total_episodes']}, "
            f"expected {len(TASK_NAMES) * EPISODES_PER_TASK}"
        )

    print("Loading meta (episodes / stats / tasks) ...")
    src_episodes = load_jsonl(src_root / "meta" / "episodes.jsonl")
    src_stats = load_jsonl(src_root / "meta" / "episodes_stats.jsonl")
    src_tasks = load_jsonl(src_root / "meta" / "tasks.jsonl")
    if len(src_episodes) != info["total_episodes"]:
        raise RuntimeError("episodes.jsonl length mismatch")
    if len(src_stats) != info["total_episodes"]:
        raise RuntimeError("episodes_stats.jsonl length mismatch")

    src_task_text_to_index = {row["task"]: int(row["task_index"]) for row in src_tasks}
    old_idx_to_text = {int(row["task_index"]): row["task"] for row in src_tasks}
    # If duplicate task texts exist, keep first; warn.
    if len(src_task_text_to_index) != len(src_tasks):
        print(
            f"[warn] duplicate task texts in tasks.jsonl: "
            f"{len(src_tasks)} rows -> {len(src_task_text_to_index)} unique",
            file=sys.stderr,
        )

    selected = args.tasks if args.tasks else list(TASK_NAMES)
    unknown = [t for t in selected if t not in TASK_NAMES]
    if unknown:
        raise SystemExit(f"Unknown tasks: {unknown}")

    dst_root.mkdir(parents=True, exist_ok=True)
    name_to_id = {n: i for i, n in enumerate(TASK_NAMES)}

    for task_name in selected:
        split_one_task(
            src_root=src_root,
            dst_root=dst_root,
            task_name=task_name,
            task_id=name_to_id[task_name],
            src_episodes=src_episodes,
            src_stats=src_stats,
            old_idx_to_text=old_idx_to_text,
            src_info=info,
            workers=args.workers,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
