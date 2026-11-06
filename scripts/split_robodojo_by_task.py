#!/usr/bin/env python3
"""Split the packed RoboDojo LeRobot v3.0 dataset into per-task LeRobot v2.1 datasets.

Why this is needed
------------------
The upstream release (``OpenMOSS-Team/robodojo-lerobot-v3.0``) is a single
LeRobot **v3.0** dataset that packs 35 tasks (3,500 episodes) into 3 parquet
files and 593 mp4 files, and distinguishes tasks only by ``task_index``.
The FastWAM loader (``fastwam.datasets.lerobot.base_lerobot_dataset_yrc``)
uses the vendored LeRobot **v2.1** metadata reader, which expects

    meta/info.json, meta/tasks.jsonl, meta/episodes.jsonl,
    meta/episodes_stats.jsonl,
    data/chunk-000/episode_000000.parquet,
    videos/chunk-000/<video_key>/episode_000000.mp4

i.e. one parquet and one mp4 per episode. This script performs that conversion
while splitting the data into one directory per task, so that a data config can
simply list ``dataset_dirs`` the same way the RoboTwin datasets do.

Episode boundaries
------------------
Episodes are contiguous per task in the upstream file (task k occupies
``episode_index`` 100k..100k+99), and ``meta/episodes`` provides exact
``from_timestamp``/``to_timestamp`` for every camera, so video segments can be
cut deterministically.

Video re-encoding
-----------------
``ffmpeg -c copy`` was measured to produce an off-by-one frame count on ~5% of
episodes (keyframe snapping), which would shift every frame relative to the
action. We therefore re-encode to H.264 and verify ``nb_frames`` against the
episode length; any mismatch aborts the run instead of silently corrupting the
alignment.

Example
-------
    python scripts/split_robodojo_by_task.py \\
        --src /mnt/data/oss/data/dataset/robodojo-lerobot-v3.0 \\
        --dst /mnt/data/oss/data/dataset/robodojo-lerobot-tasks \\
        --workers 16

    # only a subset (directory slugs)
    python scripts/split_robodojo_by_task.py \\
        --src ... --dst ... --tasks fasten_screws insert_tubes
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd

LOGGER = logging.getLogger("split_robodojo")

CAMERA_KEYS: Tuple[str, ...] = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)

# Instruction text (verbatim from meta/tasks.parquet) -> directory slug.
# Slugs follow the official RoboDojo task names where the mapping is
# unambiguous; the two tasks that are not in the public 42-task catalogue keep
# a descriptive slug instead of a guessed official name.
TASK_SLUGS: Dict[str, str] = {
    "Arrange the numbers from left to right to form the largest possible number, and place them on the pad.": "arrange_largest_number",
    "Build a tower using the wooden blocks and wooden boards.": "build_tower",
    "Sort the objects by category into the three baskets.": "classify_objects",
    "Cover the blocks from left to right, remember their colors, then uncover them in the order: red, green, and blue.": "cover_blocks",
    "Pick up the coin from the holder and insert it precisely into the coin bank.": "deposit_coin",
    'Arrange the letters to spell "RoboDojo" in a row.': "spell_robodojo",
    "Insert and tighten each screw into the nut of the same color.": "fasten_screws",
    "Place the four eggs from the basket into the egg holder, then close the lid.": "fill_egg_holder",
    "Hold the pen holder with one hand, place all pens into it with the other hand, then put it back down.": "fill_pen_holder",
    "Fold the clothes neatly.": "fold_clothes",
    "Hang all the mugs on the mug rack.": "hang_mugs",
    "Observe the object placement order, remember it, then place the corresponding objects into the basket in the same order.": "imitate_sorting_sequence",
    "Pick up the key, hand it over to the other hand, insert it into the keyhole, then turn it.": "insert_key",
    "Insert the three tubes into the rack one by one.": "insert_tubes",
    "Wait for the opponent to discard a tile, then declare a kong with the matching tiles.": "make_kong",
    "Pick up two slices of bread, place them into the toaster, and press the lever down.": "make_toast",
    "Remember the first object on the conveyor, then pick the matching object when it appears again.": "match_and_pick_from_conveyor",
    "Place the mouse on the mouse pad, push the keyboard into the frame, put the figurine on the stand, place the alarm clock on the drawer, then open the drawer and put all remaining miscellaneous items inside.": "organize_table",
    "Place all the objects into the box with their front sides facing left.": "pack_objects_into_box",
    "Pick up the mallet and strike all xylophone keys from left to right.": "play_xylophone",
    "Place all stacking toy pieces onto the correct pegs.": "play_stacking_toy",
    "Play tic-tac-toe as the first player and fill the board with the opponent.": "play_tic_tac_toe",
    "Plug the charger into the power strip.": "plug_in_charger",
    "Pour all the balls from the cup into the vase.": "pour_balls_into_vase",
    "Pour the liquid from the bottle into the cup.": "pour_liquid_into_cup",
    "Press the two red buttons the required number of times according to the number cards, then press the blue button to confirm.": "press_by_number",
    "Push the T-shaped block to align it precisely with the gray T-shaped pad.": "push_t",
    "Pick up the bottles and throw them into the dustbin, using handover when needed.": "put_bottles_into_dustbin",
    "Arrange the five nesting dolls in a row from left to right, from smallest to largest.": "sort_nesting_dolls_by_size",
    "Stack the three blocks with different textures.": "stack_blocks",
    "Stack the three bowls together.": "stack_bowls",
    "Hang the headphones on the headphone stand, close the laptop, then place it into the vertical laptop stand.": "store_laptop_and_headphones",
    "Pick up the two T-shaped blocks, swap their positions, and place them back with the correct orientations.": "swap_t",
    "Swap the two blocks using the empty mat, pressing the button after each move.": "swap_blocks",
    "Pick up the broom, hand it over to the right hand, then use the dustpan to sweep the blocks.": "sweep_blocks",
}


@dataclass
class TaskGroup:
    """One RoboDojo task and the source episodes that belong to it."""

    instruction: str
    slug: str
    episode_indices: List[int]
    source_task_index: int


def _read_jsonl(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _parse_image_stat(value: Any, channels: int) -> List[List[List[float]]]:
    """Convert a RoboDojo v3 object-array image stat into a ``[C, 1, 1]`` list.

    v3 stores image statistics as an object array of per-channel nested arrays
    (``array([array([0.43])], dtype=object)``); v2.1 expects plain nested lists.
    """
    flat: List[float] = []
    for channel in np.asarray(value, dtype=object):
        scalar = channel
        while isinstance(scalar, np.ndarray) and scalar.size == 1:
            scalar = scalar.reshape(-1)[0]
        flat.append(float(scalar))
    if len(flat) != channels:
        raise ValueError(f"expected {channels} image channels, got {len(flat)}")
    return [[[v]] for v in flat]


def _vector_stats(array: np.ndarray, dim: int) -> Dict[str, Any]:
    """Compute LeRobot v2.1 style statistics for a ``[T, dim]`` array."""
    if array.ndim != 2 or array.shape[1] != dim:
        raise ValueError(f"expected [{dim}] feature, got shape {array.shape}")
    return {
        "min": array.min(axis=0).astype(float).tolist(),
        "max": array.max(axis=0).astype(float).tolist(),
        "mean": array.mean(axis=0).astype(float).tolist(),
        "std": array.std(axis=0).astype(float).tolist(),
        "count": [int(array.shape[0])],
    }


def _scalar_stats(array: np.ndarray) -> Dict[str, Any]:
    """Compute LeRobot v2.1 style statistics for a scalar column."""
    values = array.astype(float).reshape(-1, 1)
    return _vector_stats(values, 1)


def _episode_stats(
    table: pa.Table,
    image_stats: Dict[str, Dict[str, Any]],
    feature_shapes: Dict[str, int],
) -> Dict[str, Any]:
    """Build one ``episodes_stats.jsonl`` record from a single-episode table."""
    stats: Dict[str, Any] = {}
    for key, dim in feature_shapes.items():
        column = np.asarray(table.column(key).to_pylist(), dtype=float)
        stats[key] = _vector_stats(column, dim)
    for key in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
        column = np.asarray(table.column(key).to_pylist(), dtype=float)
        stats[key] = _scalar_stats(column)
    stats.update(image_stats)
    return stats


def _run(cmd: Sequence[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr[-2000:]}")


def _probe_frames(ffprobe: str, path: Path) -> int:
    proc = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}: {proc.stderr[-500:]}")
    raw = proc.stdout.strip()
    if not raw:
        raise RuntimeError(f"ffprobe returned no frame count for {path}")
    return int(raw)


def _extract_video(
    ffmpeg: str,
    ffprobe: str,
    source: Path,
    target: Path,
    start: float,
    end: float,
    expected_frames: int,
    crf: int,
    overwrite: bool,
    scratch_dir: Path,
) -> None:
    """Cut ``[start, end)`` out of a packed video and verify the frame count.

    ``target`` lives on ossfs, and ffmpeg cannot finalize an mp4 there
    ("Error writing trailer: Invalid argument"), so the encode is written to a
    NAS scratch directory and only moved into place once it is complete.
    """
    if target.exists() and not overwrite:
        if _probe_frames(ffprobe, target) != expected_frames:
            raise RuntimeError(f"existing file has wrong frame count: {target}")
        return

    tmp = scratch_dir / f"{uuid.uuid4().hex}.mp4"
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-ss", f"{start:.6f}", "-to", f"{end:.6f}", "-i", str(source),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-an", "-fps_mode", "passthrough",
        str(tmp),
    ]
    try:
        _run(cmd)
        frames = _probe_frames(ffprobe, tmp)
        if frames != expected_frames:
            raise RuntimeError(
                f"frame mismatch for {target.name}: expected {expected_frames}, got {frames} "
                f"(source {source.name} @ {start:.3f}-{end:.3f})"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(tmp), str(target))
    finally:
        if tmp.exists():
            tmp.unlink()


def _build_task_groups(episodes: pd.DataFrame, tasks: Dict[int, str]) -> List[TaskGroup]:
    """Group source episodes by task and attach output directory slugs."""
    groups: List[TaskGroup] = []
    missing: List[str] = []
    for task_index in sorted(tasks):
        instruction = tasks[task_index]
        slug = TASK_SLUGS.get(instruction)
        if slug is None:
            missing.append(instruction)
            continue
        subset = episodes.loc[episodes["task_index"] == task_index, "episode_index"]
        groups.append(
            TaskGroup(
                instruction=instruction,
                slug=slug,
                episode_indices=sorted(int(i) for i in subset),
                source_task_index=task_index,
            )
        )
    if missing:
        raise KeyError(
            "no output slug configured for %d task(s):\n  %s"
            % (len(missing), "\n  ".join(missing))
        )
    return groups


def _write_meta(
    dst: Path,
    group: TaskGroup,
    lengths: List[int],
    feature_specs: Dict[str, Any],
) -> None:
    meta_dir = dst / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    # FastWAM's existing datasets (robotwin2.0-fastwam*) describe video features
    # as [H, W, C] and advertise the codec that is actually written to disk.
    # The upstream v3 spec is [C, H, W] / AV1, so rewrite it for consistency.
    features = {key: dict(spec) for key, spec in feature_specs.items()}
    for key in CAMERA_KEYS:
        if key not in features:
            continue
        spec = features[key]
        height = int(spec["info"]["video.height"])
        width = int(spec["info"]["video.width"])
        spec["shape"] = [height, width, 3]
        spec["names"] = ["height", "width", "rgb"]
        spec["info"] = dict(spec["info"])
        spec["info"].update(
            {
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "video.fps": 25,
                "video.channels": 3,
                "has_audio": False,
            }
        )

    info = {
        "codebase_version": "v2.1",
        "robot_type": "unified_robot",
        "total_episodes": len(group.episode_indices),
        "total_frames": int(sum(lengths)),
        "total_tasks": 1,
        "total_videos": int(len(group.episode_indices) * len(CAMERA_KEYS)),
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": 25,
        "splits": {"train": f"0:{len(group.episode_indices)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }
    (meta_dir / "info.json").write_text(json.dumps(info, indent=4), encoding="utf-8")
    _write_jsonl(meta_dir / "tasks.jsonl", [{"task_index": 0, "task": group.instruction}])
    _write_jsonl(
        meta_dir / "episodes.jsonl",
        [
            {"episode_index": i, "tasks": [group.instruction], "task_indices": [0], "length": length}
            for i, length in enumerate(lengths)
        ],
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, default=Path("/mnt/data/oss/data/dataset/robodojo-lerobot-v3.0"))
    parser.add_argument("--dst", type=Path, default=Path("/mnt/data/oss/data/dataset/robodojo-lerobot-tasks"))
    parser.add_argument("--tasks", nargs="*", default=None, help="only convert these directory slugs")
    parser.add_argument("--workers", type=int, default=16, help="parallel ffmpeg workers")
    parser.add_argument("--crf", type=int, default=18, help="libx264 CRF (lower = better quality)")
    parser.add_argument("--ffmpeg", type=str, default=os.environ.get("FFMPEG_BIN", "ffmpeg"))
    parser.add_argument("--ffprobe", type=str, default=os.environ.get("FFPROBE_BIN", "ffprobe"))
    parser.add_argument(
        "--scratch", type=Path, default=Path("/mnt/data/nas/yangrc/tmp"),
        help="local directory for ffmpeg output; ossfs cannot finalize mp4 files",
    )
    parser.add_argument("--overwrite", action="store_true", help="re-encode existing videos")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    src: Path = args.src
    if not (src / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"not a LeRobot dataset: {src}")

    info = json.loads((src / "meta" / "info.json").read_text(encoding="utf-8"))
    if not str(info.get("codebase_version", "")).startswith("v3"):
        raise ValueError(f"expected a v3.0 source dataset, got {info.get('codebase_version')!r}")

    # v3 keeps the task catalogue in meta/tasks.parquet (instruction is the index).
    tasks_table = pq.read_table(src / "meta" / "tasks.parquet").to_pandas()
    tasks_by_index: Dict[int, str] = {
        int(row["task_index"]): str(instruction) for instruction, row in tasks_table.iterrows()
    }
    instruction_to_index: Dict[str, int] = {name: index for index, name in tasks_by_index.items()}
    if len(instruction_to_index) != len(tasks_by_index):
        raise ValueError("duplicate instruction strings in meta/tasks.parquet")

    # v3 episodes carry the instruction list but no task_index column.
    episodes = pq.read_table(src / "meta" / "episodes").to_pandas()
    wanted_columns = [
        "episode_index", "tasks", "length", "dataset_from_index", "dataset_to_index",
    ] + [column for column in episodes.columns if column.startswith("videos/")]
    episodes = episodes[wanted_columns]
    episodes["task_index"] = episodes["tasks"].apply(
        lambda value: instruction_to_index[str(value[0])]
    )
    episodes = episodes.set_index("episode_index", drop=False)

    feature_specs: Dict[str, Any] = {}
    vector_dims: Dict[str, int] = {}
    for key, spec in info["features"].items():
        feature_specs[key] = spec
        if key in CAMERA_KEYS:
            continue
        if spec["dtype"] in ("float32", "int64") and len(spec.get("shape", [])) == 1 and spec["shape"][0] > 1:
            vector_dims[key] = int(spec["shape"][0])

    groups = _build_task_groups(episodes, tasks_by_index)
    if args.tasks:
        wanted = set(args.tasks)
        groups = [g for g in groups if g.slug in wanted]
        unknown = wanted - {g.slug for g in groups}
        if unknown:
            raise KeyError(f"unknown task slugs: {sorted(unknown)}")

    LOGGER.info("converting %d task(s) from %s -> %s", len(groups), src, args.dst)

    scratch_dir = args.scratch / f"robodojo_split_{uuid.uuid4().hex[:8]}"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("ffmpeg scratch directory: %s", scratch_dir)

    parquet_files = sorted((src / "data").glob("chunk-*/file-*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"no data parquet under {src / 'data'}")
    full_table = pa.concat_tables([pq.read_table(path) for path in parquet_files])
    total_rows = full_table.num_rows
    if total_rows != int(info["total_frames"]):
        raise ValueError(f"data rows {total_rows} != info total_frames {info['total_frames']}")

    # Per-episode image statistics, copied verbatim from the v3 metadata.
    image_stat_columns = {
        key: [f"stats/{key}/{name}" for name in ("min", "max", "mean", "std", "count")]
        for key in CAMERA_KEYS
    }
    meta_episodes = pq.read_table(src / "meta" / "episodes").to_pandas().set_index("episode_index")

    manifest: Dict[str, Any] = {}
    for group in groups:
        dst = args.dst / group.slug
        data_dir = dst / "data" / "chunk-000"
        data_dir.mkdir(parents=True, exist_ok=True)

        ordered = sorted(group.episode_indices)
        lengths: List[int] = []
        stats_rows: List[Dict[str, Any]] = []
        video_jobs: List[Tuple[Path, Path, float, float, int]] = []
        running_index = 0

        for local_index, source_index in enumerate(ordered):
            row = episodes.loc[source_index]
            start = int(row["dataset_from_index"])
            length = int(row["length"])
            if int(row["dataset_to_index"]) - start != length:
                raise ValueError(f"episode {source_index} has inconsistent row range")

            # The upstream video timeline is the ground truth for pixels: a few
            # episodes (23 of 3500) carry one more parquet row than the cut
            # [from_timestamp, to_timestamp) actually contains. Use the shorter
            # of the two so parquet rows and decoded frames stay aligned.
            segments: List[Tuple[str, Path, float, float]] = []
            effective_length = length
            for camera in CAMERA_KEYS:
                cam_key = f"videos/{camera}"
                video_start = float(row[f"{cam_key}/from_timestamp"])
                video_end = float(row[f"{cam_key}/to_timestamp"])
                available = int(round((video_end - video_start) * float(info["fps"])))
                if abs(available - length) > 1:
                    raise ValueError(
                        f"episode {source_index} camera {camera}: video holds {available} frames, "
                        f"parquet has {length}"
                    )
                effective_length = min(effective_length, available)
                source_file = src / cam_key / "chunk-000" / f"file-{int(row[f'{cam_key}/file_index']):03d}.mp4"
                segments.append((camera, source_file, video_start, video_end))
            if effective_length != length:
                LOGGER.warning(
                    "episode %d: trimming %d parquet row(s) to match the video (%d -> %d frames)",
                    source_index, length - effective_length, length, effective_length,
                )
            length = effective_length

            table = full_table.slice(start, length)
            table = table.set_column(
                table.schema.get_field_index("episode_index"), "episode_index",
                pa.array(np.full(length, local_index, dtype=np.int64)),
            )
            table = table.set_column(
                table.schema.get_field_index("index"), "index",
                pa.array(np.arange(running_index, running_index + length, dtype=np.int64)),
            )
            table = table.set_column(
                table.schema.get_field_index("frame_index"), "frame_index",
                pa.array(np.arange(length, dtype=np.int64)),
            )
            table = table.set_column(
                table.schema.get_field_index("task_index"), "task_index",
                pa.array(np.zeros(length, dtype=np.int64)),
            )
            pq.write_table(table, data_dir / f"episode_{local_index:06d}.parquet")

            timestamps = np.asarray(table.column("timestamp").to_pylist(), dtype=float)
            if not np.allclose(timestamps, np.arange(length) / float(info["fps"]), atol=1e-6):
                raise ValueError(f"episode {source_index} timestamps are not contiguous from 0")

            image_stats: Dict[str, Dict[str, Any]] = {}
            for key, columns in image_stat_columns.items():
                values = meta_episodes.loc[source_index]
                image_stats[key] = {
                    "min": _parse_image_stat(values[columns[0]], 3),
                    "max": _parse_image_stat(values[columns[1]], 3),
                    "mean": _parse_image_stat(values[columns[2]], 3),
                    "std": _parse_image_stat(values[columns[3]], 3),
                    "count": [int(np.asarray(values[columns[4]], dtype=float).reshape(-1)[0])],
                }
            stats_rows.append(
                {"episode_index": local_index, "stats": _episode_stats(table, image_stats, vector_dims)}
            )

            for camera, source_file, video_start, video_end in segments:
                target_file = dst / "videos" / "chunk-000" / camera / f"episode_{local_index:06d}.mp4"
                # Frame-exact cut: start + length/fps, not the rounded to_timestamp.
                cut_end = video_start + length / float(info["fps"])
                video_jobs.append((source_file, target_file, video_start, cut_end, length))

            lengths.append(length)
            running_index += length

        _write_meta(dst, group, lengths, feature_specs)
        _write_jsonl(dst / "meta" / "episodes_stats.jsonl", stats_rows)

        manifest[group.slug] = {
            "instruction": group.instruction,
            "source_task_index": group.source_task_index,
            "episodes": len(ordered),
            "frames": int(sum(lengths)),
            "videos": len(video_jobs),
        }
        LOGGER.info(
            "%s: %d episodes, %d frames, %d videos queued",
            group.slug, len(ordered), sum(lengths), len(video_jobs),
        )

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(
                    _extract_video, args.ffmpeg, args.ffprobe,
                    source, target, start, end, length, args.crf, args.overwrite, scratch_dir,
                ): target
                for source, target, start, end, length in video_jobs
            }
            for future in as_completed(futures):
                future.result()
        LOGGER.info("%s: videos done", group.slug)

    shutil.rmtree(scratch_dir, ignore_errors=True)
    (args.dst / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOGGER.info("wrote manifest with %d tasks to %s", len(manifest), args.dst / "manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
