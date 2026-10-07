import json
from pathlib import Path

import numpy as np
import pytest

from fastwam.diagnostics.evaluation_report import (
    comparisons, paired_outcomes, read_manifest, trajectory_metrics, wilson, write_report,
)
from fastwam.diagnostics.traj_dump import TrajEpisodeRecorder, extract_step_sensors


def test_wilson_extremes_and_invalid_denominator():
    assert wilson(0, 100)[1] == pytest.approx(.0369935)
    assert wilson(1, 100)[0] == pytest.approx(.9630065)
    assert wilson(.5, None) is None
    with pytest.raises(ValueError):
        wilson(.333, 10)


def test_two_arms_cannot_cancel_and_grippers_excluded():
    action = np.zeros((4, 14))
    action[:, 6] = [0, 1, 0, 1]
    left = np.zeros((4, 7))
    left[:, 0] = [1, 2, 3, 4]
    right = -left
    metrics, _ = trajectory_metrics({"action": action, "left_ee": left, "right_ee": right})
    assert metrics["left_ee_path_m"] == metrics["right_ee_path_m"] == 3
    assert metrics["joint_delta_mean"] == 0
    assert metrics["replan_boundary_jump_mean"] is None


def test_matched_comparison_ignores_extra_easy_task():
    r = {"baseline": "base", "runs": ["base", "new"], "scores": [
        {"run": "base", "task": "a", "domain": "clean", "rate": .5},
        {"run": "new", "task": "a", "domain": "clean", "rate": .4},
        {"run": "new", "task": "easy", "domain": "clean", "rate": 1.},
    ]}
    assert comparisons(r)[1]["matched_delta_pp"] == pytest.approx(-10)


def test_pairing_requires_verified_scene_and_protocol():
    ep = dict(task="a", domain="clean", seed=12, instruction="open", seed_source="simulator",
              policy_seed=42, sampling="outcome_quota", pair_group="same-config", protocol=[4, 24, 24, 900])
    r = {"baseline": "base", "episodes": [dict(ep, run="base", success=False), dict(ep, run="new", success=True)]}
    assert paired_outcomes(r)[0]["fixed_failures"] == 1
    assert paired_outcomes(r)[0]["sampling"] == "selected sample only"
    r["episodes"][1]["instruction"] = "close"
    assert paired_outcomes(r) == []
    r["episodes"][1]["instruction"] = "open"
    r["episodes"].append(dict(r["episodes"][1]))
    assert paired_outcomes(r) == []  # duplicate seed is never picked arbitrarily
    r["episodes"] = r["episodes"][:2]
    r["episodes"][0]["seed_source"] = "unknown"
    assert paired_outcomes(r) == []


def test_sensor_reads_measured_joints_after_action():
    from types import SimpleNamespace
    robot = SimpleNamespace(get_left_arm_jointState=lambda: [9] * 7,
                            get_right_arm_jointState=lambda: [9] * 7,
                            get_left_arm_real_jointState=lambda: [1] * 7,
                            get_right_arm_real_jointState=lambda: [2] * 7,
                            get_left_gripper_val=lambda: .5, get_right_gripper_val=lambda: .8)
    env = SimpleNamespace(robot=robot, get_arm_pose=lambda arm: [1] * 7)
    sensors = extract_step_sensors(task_env=env)
    np.testing.assert_array_equal(sensors["proprio"], [1] * 7 + [2] * 7)


def test_flush_preserves_previous_domain_and_rejects_duplicate(tmp_path):
    final = tmp_path / "final"
    old = final / "task/episode_clean"
    old.mkdir(parents=True)
    (old / "meta.json").write_text('{"success": true}')
    staging = tmp_path / "stage"
    new = staging / "task/episode_random"
    new.mkdir(parents=True)
    (new / "meta.json").write_text('{"success": false}')
    rec = TrajEpisodeRecorder(staging, _staging_dir=staging, _final_dir=final)
    rec.flush_to_oss()
    assert (old / "meta.json").exists()
    assert (final / "task/episode_random/meta.json").exists()
    duplicate = tmp_path / "duplicate"
    (duplicate / "task/episode_clean").mkdir(parents=True)
    rec = TrajEpisodeRecorder(duplicate, _staging_dir=duplicate, _final_dir=final)
    with pytest.raises(FileExistsError):
        rec.flush_to_oss()
    assert duplicate.exists() and (old / "meta.json").exists()


def test_report_missing_results_and_html_escaping(tmp_path):
    name = "</script><script>alert(1)</script>"
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps({"runs": [{"name": name, "summaries": ["missing.json"]}]}))
    report = read_manifest(p)
    write_report(report, tmp_path / "out")
    page = (tmp_path / "out/index.html").read_text()
    assert name not in page
    assert "\\u003c/script>" in page
    assert len(report["warnings"]) >= 2


def test_duplicate_summary_rejected(tmp_path):
    (tmp_path / "s.json").write_text(json.dumps({"per_task": [{"task_name": "a", "clean_success_rate": .5}]}))
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps({"runs": [{"name": "n", "summaries": ["s.json", "s.json"]}]}))
    with pytest.raises(ValueError, match="Duplicate"):
        read_manifest(p)


def test_full_recording_no_early_stop_and_episode_metadata(tmp_path):
    rec = TrajEpisodeRecorder(tmp_path, sampling="full", target_succ=0, target_fail=0, task_name="a")
    assert rec.active and not rec.quotas_met()
    rec.begin_episode(1)
    rec.set_eval_context(seed=100003, domain="demo_clean", instruction="open", step_limit=900)
    rec.record_inference({"step": 0, "rows": []})
    sensors = dict(proprio=np.ones(14), left_ee=np.ones(7), right_ee=np.ones(7), left_gripper=0, right_gripper=0)
    rec.record_step(t=0, action=np.ones(14), sensors=sensors)
    assert not rec.finalize_episode(True)
    paths = list(tmp_path.rglob("meta.json"))
    assert len(paths) == 1
    meta = json.loads(paths[0].read_text())
    assert meta["seed"] == 100003 and meta["sampling"] == "full"
    assert paths[0].with_name("mechanism.json").exists()
    rec.begin_episode(2)
    assert rec._inferences == [] and rec._eval_context == {}


def test_legacy_npz_object_paths_not_unpickled(tmp_path):
    ep = tmp_path / "task/episode"
    ep.mkdir(parents=True)
    np.savez(ep / "traj.npz", action=np.zeros((4, 14)), attn_dump_dir=np.array([object()], dtype=object))
    (ep / "meta.json").write_text(json.dumps(dict(task="task", seed=-1, success=False)))
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps({"runs": [{"name": "a", "trajectories": [{"path": "task"}]}]}))
    report = read_manifest(p)
    assert len(report["episodes"]) == 1
    assert report["episodes"][0]["domain"] == "unknown"
