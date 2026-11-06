#!/usr/bin/env python3
"""Precompute FastWAM normalization statistics for a Hydra data config.

The training path computes ``dataset_stats.json`` on the fly when
``pretrained_norm_stats`` is null, but for a large multi-task corpus that cost
is paid on every fresh run and every rank. This script builds the training
dataset once, lets ``BaseLerobotDataset.get_dataset_stats`` aggregate the
episode statistics, and copies the resulting JSON to a stable location.

Example
-------
    STATS_OUTPUT=/mnt/data/oss/data/dataset/robodojo-lerobot-tasks/dataset_stats.json \
        python scripts/compute_dataset_stats.py data=robodojo_all
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from fastwam.utils import misc
from fastwam.utils.config_resolvers import register_default_resolvers

register_default_resolvers()
LOGGER = logging.getLogger("compute_dataset_stats")


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    output = os.environ.get("STATS_OUTPUT")
    if not output:
        raise ValueError("STATS_OUTPUT must point at the destination dataset_stats.json")
    output_path = Path(output)

    if cfg.data is None or cfg.data.get("train") is None:
        raise ValueError("A data config with `train` is required (e.g. data=robodojo_all).")
    if output_path.exists():
        raise FileExistsError(
            f"refusing to overwrite existing stats: {output_path} (delete it first if intended)"
        )

    OmegaConf.set_struct(cfg, False)
    cfg.data.train.pretrained_norm_stats = None
    OmegaConf.set_struct(cfg, True)

    work_dir = Path(tempfile.mkdtemp(prefix="fastwam_stats_", dir="/tmp/opencode"))
    misc.register_work_dir(work_dir)
    LOGGER.info("Building train dataset (work dir: %s)", work_dir)

    instantiate(cfg.data.train)

    produced = work_dir / "dataset_stats.json"
    if not produced.is_file():
        raise FileNotFoundError(f"dataset stats were not written to {produced}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_name(output_path.name + ".tmp")
    shutil.copyfile(produced, tmp)
    tmp.replace(output_path)
    shutil.rmtree(work_dir, ignore_errors=True)
    LOGGER.info("wrote %s", output_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
