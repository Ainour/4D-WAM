#!/usr/bin/env python3
"""Normalize RoboDojo per-task LeRobot v2.1 metadata to the FastWAM layout.

``scripts/split_robodojo_by_task.py`` copies the video feature spec verbatim
from the upstream LeRobot v3.0 release, which stores image dimensions as
``[C, H, W]`` and advertises the original AV1 codec. The FastWAM datasets
(``robotwin2.0-fastwam``, ``robotwin2.0-fastwam-select``) instead describe
videos as ``[H, W, C]`` and report the codec that is actually on disk. This
script patches the existing split in place (idempotent) and validates that
parquet / video / meta counts are consistent.

Example
-------
    python scripts/fix_robodojo_meta.py \\
        --root /mnt/data/oss/data/dataset/robodojo-lerobot-tasks
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

import av

LOGGER = logging.getLogger("fix_robodojo_meta")

VIDEO_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
VIDEO_NAMES = ["height", "width", "rgb"]


def _read_jsonl(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _probe_video(path: Path) -> Dict[str, Any]:
    """Return the same ``video.*`` fields LeRobot writes in ``info.json``."""
    logging.getLogger("libav").setLevel(av.logging.ERROR)
    with av.open(str(path), "r") as container:
        if not container.streams.video:
            raise ValueError(f"no video stream in {path}")
        stream = container.streams.video[0]
        pix_fmt = stream.pix_fmt or ""
        if "gray" in pix_fmt or "depth" in pix_fmt or "monochrome" in pix_fmt:
            channels = 1
        elif "rgba" in pix_fmt or "yuva" in pix_fmt:
            channels = 4
        elif "rgb" in pix_fmt or "yuv" in pix_fmt:
            channels = 3
        else:
            raise ValueError(f"unknown pix_fmt {pix_fmt!r} in {path}")
        return {
            "video.height": int(stream.height),
            "video.width": int(stream.width),
            "video.codec": str(stream.codec_context.name),
            "video.pix_fmt": pix_fmt,
            "video.is_depth_map": False,
            "video.fps": int(stream.average_rate),
            "video.channels": channels,
            "has_audio": bool(container.streams.audio),
        }


def _first_existing(paths: Iterable[Path]) -> Path | None:
    for path in paths:
        if path.is_file():
            return path
    return None


def _normalize_task(task_dir: Path, apply: bool) -> Dict[str, Any]:
    info_path = task_dir / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))

    probe_path = _first_existing(
        (task_dir / "videos" / "chunk-000" / key / "episode_000000.mp4" for key in VIDEO_KEYS)
    )
    if probe_path is None:
        raise FileNotFoundError(f"no sample video under {task_dir / 'videos'}")

    probe = _probe_video(probe_path)
    for key in VIDEO_KEYS:
        feature = info["features"].get(key)
        if feature is None or feature.get("dtype") != "video":
            raise KeyError(f"{info_path}: expected video feature {key!r}")

        height = int(feature.get("info", {}).get("video.height", probe["video.height"]))
        width = int(feature.get("info", {}).get("video.width", probe["video.width"]))
        channels = int(probe["video.channels"])
        feature["shape"] = [height, width, channels]
        feature["names"] = list(VIDEO_NAMES)
        feature["info"] = dict(probe)

    parquet_files = sorted((task_dir / "data" / "chunk-000").glob("episode_*.parquet"))
    video_files = sorted((task_dir / "videos").rglob("*.mp4"))
    episodes = _read_jsonl(task_dir / "meta" / "episodes.jsonl")
    episodes_stats = _read_jsonl(task_dir / "meta" / "episodes_stats.jsonl")
    tasks = _read_jsonl(task_dir / "meta" / "tasks.jsonl")

    total_frames = sum(int(row["length"]) for row in episodes)
    expected = {
        "total_episodes": len(episodes),
        "total_frames": total_frames,
        "total_videos": len(video_files),
        "total_tasks": len(tasks),
    }
    problems = [
        f"{name}: info={info.get(name)} actual={actual}"
        for name, actual in expected.items()
        if int(info.get(name, -1)) != actual
    ]
    if not parquet_files:
        problems.append("no parquet files")
    if len(episodes) != len(episodes_stats):
        problems.append(
            f"episodes.jsonl={len(episodes)} vs episodes_stats.jsonl={len(episodes_stats)}"
        )
    if problems:
        raise ValueError(f"{task_dir.name}: inconsistent metadata:\n  " + "\n  ".join(problems))

    if apply:
        tmp = info_path.with_name(info_path.name + ".tmp")
        tmp.write_text(json.dumps(info, indent=4) + "\n", encoding="utf-8")
        tmp.replace(info_path)

    return {
        "task": task_dir.name,
        "episodes": len(episodes),
        "frames": total_frames,
        "videos": len(video_files),
        "codec": probe["video.codec"],
        "fps": probe["video.fps"],
        "shape": [probe["video.height"], probe["video.width"], probe["video.channels"]],
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/mnt/data/oss/data/dataset/robodojo-lerobot-tasks"),
        help="root that contains one LeRobot v2.1 directory per task",
    )
    parser.add_argument("--dry-run", action="store_true", help="validate without writing")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    root: Path = args.root
    if not root.is_dir():
        raise FileNotFoundError(f"not a directory: {root}")

    task_dirs = sorted(path for path in root.iterdir() if (path / "meta" / "info.json").is_file())
    if not task_dirs:
        raise FileNotFoundError(f"no task datasets under {root}")

    LOGGER.info("%s %d task(s) under %s", "validating" if args.dry_run else "normalizing", len(task_dirs), root)
    summary = [_normalize_task(task_dir, apply=not args.dry_run) for task_dir in task_dirs]

    for row in summary:
        LOGGER.info(
            "%-32s episodes=%-4d frames=%-7d videos=%-4d codec=%-4s fps=%-2d shape=%s",
            row["task"], row["episodes"], row["frames"], row["videos"],
            row["codec"], row["fps"], row["shape"],
        )

    manifest_path = root / "manifest.json"
    if manifest_path.is_file() and not args.dry_run:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        missing = sorted(set(manifest) - {row["task"] for row in summary})
        if missing:
            raise KeyError(f"manifest lists tasks with no dataset directory: {missing}")
        for row in summary:
            manifest[row["task"]]["frames"] = row["frames"]
        tmp = manifest_path.with_name(manifest_path.name + ".tmp")
        tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        tmp.replace(manifest_path)
        LOGGER.info("refreshed frame counts in %s", manifest_path)

    LOGGER.info("done: %d task(s), %d frames total", len(summary), sum(row["frames"] for row in summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
