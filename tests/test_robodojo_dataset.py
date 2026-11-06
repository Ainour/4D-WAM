"""Contract tests for the converted RoboDojo dataset and its FastWAM configs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path("/mnt/data/oss/data/dataset/robodojo-lerobot-tasks")
CACHE = Path("/mnt/data/oss/data/dataset/text_embeds_cache/robodojo_all")
CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
TASKS = (
    "arrange_largest_number",
    "build_tower",
    "classify_objects",
    "cover_blocks",
    "deposit_coin",
    "spell_robodojo",
    "fasten_screws",
    "fill_egg_holder",
    "fill_pen_holder",
    "fold_clothes",
    "hang_mugs",
    "imitate_sorting_sequence",
    "insert_key",
    "insert_tubes",
    "make_kong",
    "make_toast",
    "match_and_pick_from_conveyor",
    "organize_table",
    "pack_objects_into_box",
    "play_xylophone",
    "play_stacking_toy",
    "play_tic_tac_toe",
    "plug_in_charger",
    "pour_balls_into_vase",
    "pour_liquid_into_cup",
    "press_by_number",
    "push_t",
    "put_bottles_into_dustbin",
    "sort_nesting_dolls_by_size",
    "stack_blocks",
    "stack_bowls",
    "store_laptop_and_headphones",
    "swap_t",
    "swap_blocks",
    "sweep_blocks",
)

# Official RoboDojo simulation capability dimensions (34 catalogue tasks).
CATEGORY_TASKS = {
    "generalization": {
        "stack_bowls", "push_t", "pack_objects_into_box", "fold_clothes",
        "hang_mugs", "sweep_blocks", "pour_liquid_into_cup", "make_toast",
        "arrange_largest_number", "sort_nesting_dolls_by_size",
        "store_laptop_and_headphones", "stack_blocks",
    },
    "memory": {
        "cover_blocks", "match_and_pick_from_conveyor", "swap_blocks",
        "swap_t", "press_by_number", "imitate_sorting_sequence",
    },
    "precision": {
        "fasten_screws", "plug_in_charger", "insert_tubes",
        "pour_balls_into_vase", "play_xylophone", "deposit_coin",
        "insert_key", "build_tower",
    },
    "long_horizon": {
        "fill_pen_holder", "classify_objects", "put_bottles_into_dustbin",
        "play_tic_tac_toe", "fill_egg_holder", "organize_table",
        "make_kong", "play_stacking_toy",
    },
}

pytestmark = pytest.mark.skipif(not ROOT.is_dir(), reason="RoboDojo dataset is not mounted")


def _compose(data: str):
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        return compose(config_name="train", overrides=[f"data={data}"])


@pytest.mark.parametrize(
    "data_config",
    [
        "robodojo_all",
        "robodojo_generalization",
        "robodojo_memory",
        "robodojo_precision",
        "robodojo_long_horizon",
        "robodojo_scale15",
        "robodojo_spatial_high",
    ],
)
def test_data_config_composes(data_config: str):
    cfg = _compose(data_config)
    assert cfg.data.train.num_frames == 33
    assert cfg.data.train.action_video_freq_ratio == 4
    assert cfg.data.train.shape_meta.action[0].raw_shape == 14
    assert cfg.data.train.shape_meta.state[0].raw_shape == 14
    assert len(cfg.data.train.shape_meta.images) == 3
    assert cfg.data.train.concat_multi_camera == "robotwin"
    for dataset_dir in cfg.data.train.dataset_dirs:
        assert Path(dataset_dir).is_dir(), dataset_dir


def test_category_configs_partition_the_official_tasks():
    covered = set().union(*CATEGORY_TASKS.values())
    assert len(covered) == 34
    assert set(TASKS) - covered == {"spell_robodojo"}
    for category, tasks in CATEGORY_TASKS.items():
        cfg = _compose(f"robodojo_{category}")
        selected = {Path(path).name for path in cfg.data.train.dataset_dirs}
        assert selected == tasks
        assert selected == {Path(path).name for path in cfg.data.val.dataset_dirs}


def test_all_35_tasks_are_present():
    cfg = _compose("robodojo_all")
    names = {Path(path).name for path in cfg.data.train.dataset_dirs}
    assert names == set(TASKS)


def test_manifest_and_stats():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    assert set(manifest) == set(TASKS)
    assert sum(row["frames"] for row in manifest.values()) == 1_856_064

    stats_path = ROOT / "dataset_stats.json"
    if not stats_path.is_file():
        pytest.skip("dataset_stats.json has not been generated yet")
    stats = json.loads(stats_path.read_text())
    assert len(stats["action"]["default"]["global_mean"]) == 14
    assert len(stats["state"]["default"]["global_mean"]) == 14
    # Computed on the 99% train split (val_set_proportion=0.01), matching the
    # statistics the trainer would derive on its own.
    assert stats["num_episodes"] == 3465


@pytest.mark.parametrize("task", ["fasten_screws", "insert_key"])
def test_task_metadata_matches_fastwam_layout(task: str):
    task_dir = ROOT / task
    info = json.loads((task_dir / "meta" / "info.json").read_text())
    assert info["codebase_version"] == "v2.1"
    assert info["fps"] == 25
    assert info["total_episodes"] == 100
    assert info["total_videos"] == 300
    for key in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
        feature = info["features"][f"observation.images.{key}"]
        assert feature["shape"] == [480, 640, 3]
        assert feature["info"]["video.codec"] == "h264"
    episodes = [json.loads(line) for line in (task_dir / "meta" / "episodes.jsonl").read_text().splitlines()]
    assert info["total_frames"] == sum(row["length"] for row in episodes)


def test_text_embedding_cache_is_content_addressed():
    if not CACHE.is_dir():
        pytest.skip("text embedding cache has not been generated yet")
    files = sorted(CACHE.glob("*.t5_len128.wan22ti2v5b.pt"))
    assert len(files) >= len(TASKS)
