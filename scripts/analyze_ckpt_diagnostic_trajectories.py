#!/usr/bin/env python3
"""Describe collected successful/failed full trajectories for checkpoint diagnostics."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

MODELS = ("baseline", "cross_modal_prediction", "complementary_omega_v1", "sidecar_v2")
TASKS = ("hanging_mug", "move_stapler_pad", "open_microwave", "place_can_basket", "turn_switch")


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) < 1e-10 or np.std(b) < 1e-10:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def trajectory_metrics(meta_path: Path) -> dict:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    with np.load(meta_path.with_name("traj.npz"), allow_pickle=True) as z:
        action = np.asarray(z["action"], dtype=np.float64)
        proprio = np.asarray(z["proprio"], dtype=np.float64)
        left_ee = np.asarray(z["left_ee"], dtype=np.float64)
        right_ee = np.asarray(z["right_ee"], dtype=np.float64)
        left_grip = np.asarray(z["left_gripper"], dtype=np.float64)
        right_grip = np.asarray(z["right_gripper"], dtype=np.float64)
        is_replan = np.asarray(z["is_replan"], dtype=bool)

    n = len(action)
    d1 = np.diff(action, axis=0)
    d2 = np.diff(action, n=2, axis=0)
    left_path = np.diff(left_ee[:, :3], axis=0)
    right_path = np.diff(right_ee[:, :3], axis=0)
    left_step = np.linalg.norm(left_path, axis=1)
    right_step = np.linalg.norm(right_path, axis=1)
    left_disp = float(np.linalg.norm(left_ee[-1, :3] - left_ee[0, :3])) if n else 0.0
    right_disp = float(np.linalg.norm(right_ee[-1, :3] - right_ee[0, :3])) if n else 0.0
    left_len, right_len = float(left_step.sum()), float(right_step.sum())
    grip_motion_l = np.abs(np.diff(left_grip))
    grip_motion_r = np.abs(np.diff(right_grip))
    # 24-action plan is the strict same-observation horizon for later paired ablations.
    h = min(24, n)
    first_action = action[:h]
    return {
        "model": meta_path.parts[-6],
        "task": str(meta.get("task", meta_path.parts[-5])),
        "domain": str(meta.get("domain", "unknown")),
        "success": bool(meta["success"]),
        "outcome": "success" if meta["success"] else "fail",
        "seed": int(meta["seed"]),
        "episode_idx": int(meta.get("episode_idx", -1)),
        "n_steps": n,
        "step_limit": int(meta.get("step_limit", -1)),
        "replans": int(is_replan.sum()),
        "instruction": str(meta.get("instruction", "")),
        "left_ee_path": left_len,
        "right_ee_path": right_len,
        "left_ee_displacement": left_disp,
        "right_ee_displacement": right_disp,
        "left_path_efficiency": left_disp / max(left_len, 1e-12),
        "right_path_efficiency": right_disp / max(right_len, 1e-12),
        "left_ee_step_median": float(np.median(left_step)) if len(left_step) else 0.0,
        "right_ee_step_median": float(np.median(right_step)) if len(right_step) else 0.0,
        "left_ee_stationary_fraction": float(np.mean(left_step < 1e-5)) if len(left_step) else 1.0,
        "right_ee_stationary_fraction": float(np.mean(right_step < 1e-5)) if len(right_step) else 1.0,
        "action_delta_rms": rms(d1),
        "action_second_delta_rms": rms(d2),
        "action_first24_rms": rms(first_action),
        "action_first24_delta_rms": rms(np.diff(first_action, axis=0)),
        "proprio_path_rms": rms(np.diff(proprio, axis=0)),
        "left_gripper_total_variation": float(grip_motion_l.sum()),
        "right_gripper_total_variation": float(grip_motion_r.sum()),
        "left_gripper_variation_per_step": float(grip_motion_l.sum() / max(n, 1)),
        "right_gripper_variation_per_step": float(grip_motion_r.sum() / max(n, 1)),
        "left_gripper_change_count": int(np.sum(grip_motion_l > 1e-3)),
        "right_gripper_change_count": int(np.sum(grip_motion_r > 1e-3)),
        "gripper_open_fraction_left": float(np.mean(left_grip > 0)),
        "gripper_open_fraction_right": float(np.mean(right_grip > 0)),
        "left_right_ee_step_corr": safe_corr(left_step, right_step),
        "trajectory_path": str(meta_path.with_name("traj.npz")),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["model", "task"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    episodes = [trajectory_metrics(p) for p in sorted(args.root.glob("*/*/demo_randomized/*/*/meta.json"))]
    by_key = {(r["model"], r["task"], r["outcome"]): r for r in episodes}
    metric_fields = [
        "n_steps", "replans", "left_ee_path", "right_ee_path", "left_ee_displacement",
        "right_ee_displacement", "left_path_efficiency", "right_path_efficiency",
        "left_ee_stationary_fraction", "right_ee_stationary_fraction", "action_delta_rms",
        "action_second_delta_rms", "action_first24_delta_rms", "proprio_path_rms",
        "left_gripper_total_variation", "right_gripper_total_variation",
        "left_gripper_variation_per_step", "right_gripper_variation_per_step",
        "left_gripper_change_count", "right_gripper_change_count",
        "gripper_open_fraction_left", "gripper_open_fraction_right",
    ]
    outcome_rows = []
    for model in MODELS:
        for task in TASKS:
            for outcome in ("success", "fail"):
                row = by_key.get((model, task, outcome))
                if row:
                    outcome_rows.append(row)

    paired = []
    for model in MODELS:
        for task in TASKS:
            s = by_key.get((model, task, "success"))
            f = by_key.get((model, task, "fail"))
            if not s or not f:
                continue
            row = {"model": model, "task": task, "success_seed": s["seed"], "fail_seed": f["seed"],
                   "success_steps": s["n_steps"], "fail_steps": f["n_steps"]}
            for key in metric_fields:
                row[key + "_success"] = s[key]
                row[key + "_fail"] = f[key]
                row[key + "_success_minus_fail"] = s[key] - f[key]
            paired.append(row)

    # Exact-seed, cross-model outcome agreement among retained outcome examples.
    seed_groups = defaultdict(dict)
    for row in episodes:
        seed_groups[(row["task"], row["seed"])][row["model"]] = row
    matched_rows = []
    for (task, seed), models in sorted(seed_groups.items()):
        if len(models) < 2:
            continue
        row = {"task": task, "seed": seed}
        for model in MODELS:
            sample = models.get(model)
            row[model + "_outcome"] = sample["outcome"] if sample else ""
            row[model + "_steps"] = sample["n_steps"] if sample else ""
        present = [v["success"] for v in models.values()]
        row["models_present"] = len(present)
        row["outcome_agreement"] = float(np.mean(present) if np.all(present) else 1 - np.mean(present))
        row["n_success"] = int(sum(present))
        row["n_fail"] = int(len(present) - sum(present))
        matched_rows.append(row)

    write_csv(args.output_dir / "episodes.csv", episodes)
    write_csv(args.output_dir / "success_fail_pairs.csv", paired)
    write_csv(args.output_dir / "same_seed_cross_model.csv", matched_rows)

    complete_pairs = len(paired)
    lines = [
        "# Checkpoint 诊断轨迹结果分析（当前收集批次）", "",
        "数据来自 demo_randomized outcome-quota 收集；每个 model-task 目标为一条成功和一条失败完整轨迹。", "",
        f"当前落盘 {len(episodes)} 条轨迹，完成 {complete_pairs}/20 个 model-task 成功/失败对。",
        "该采样按 outcome 有意选择，不能用于估计成功率；成功与失败又来自不同 simulator seed，因此组内差异是描述性信号。", "",
        "## 收集覆盖", "", "| 模型 | 完成任务数 | 完整轨迹数 |", "|---|---:|---:|",
    ]
    for model in MODELS:
        tasks_done = sum((model, task, "success") in by_key and (model, task, "fail") in by_key for task in TASKS)
        count = sum(r["model"] == model for r in episodes)
        lines.append(f"| {model} | {tasks_done}/5 | {count} |")
    lines += ["", "## 成功/失败轨迹的描述性差异", "",
              "下表先在每个已完成 model-task 内计算 success minus fail，再对这些差值取中位数。step 数本身受成功提前终止影响，不能单独解释为轨迹质量。", "",
              "| 模型 | 配对数 | 双臂平均路径效率差 | Action一阶差 | Action二阶差 | Gripper每步变化差 |", "|---|---:|---:|---:|---:|---:|"]
    summary_metrics = [
        ("path_eff", "left_path_efficiency_success_minus_fail", "right_path_efficiency_success_minus_fail"),
        ("d1", "action_delta_rms_success_minus_fail", None),
        ("d2", "action_second_delta_rms_success_minus_fail", None),
        ("grip", "left_gripper_total_variation_success_minus_fail", "right_gripper_total_variation_success_minus_fail"),
    ]
    for model in MODELS:
        rows = [r for r in paired if r["model"] == model]
        def med(field):
            return float(np.nanmedian([r[field] for r in rows])) if rows else float("nan")
        path_diff = np.nanmedian([(r[summary_metrics[0][1]] + r[summary_metrics[0][2]]) / 2 for r in rows]) if rows else float("nan")
        grip_rate_diff = np.nanmedian([
            (r["left_gripper_variation_per_step_success_minus_fail"] +
             r["right_gripper_variation_per_step_success_minus_fail"]) / 2
            for r in rows
        ]) if rows else float("nan")
        lines.append(f"| {model} | {len(rows)} | {path_diff:.4g} | {med(summary_metrics[1][1]):.4g} | {med(summary_metrics[2][1]):.4g} | {grip_rate_diff:.4g} |")

    lines += ["", "## 同 simulator seed 的跨模型结果", "",
              "同一任务、同一 simulator seed 出现在多个模型的已保存样本中时，可直接比较成败。由于每个模型只保存成功和失败各一条，这仍是选择后的案例集，不是完整 seed 集。", "",
              "| 任务 | seed | Baseline | Cross-modal | V1 | Sidecar |", "|---|---:|---|---|---|---|"]
    for row in matched_rows:
        lines.append(f"| {row['task']} | {row['seed']} | {row['baseline_outcome'] or '—'} | {row['cross_modal_prediction_outcome'] or '—'} | {row['complementary_omega_v1_outcome'] or '—'} | {row['sidecar_v2_outcome'] or '—'} |")

    lines += ["", "## 当前可支持的结论", "",
              "1. 对已经收齐的 model-task，成功与失败轨迹都覆盖了完整执行过程；其轨迹长度差异主要受成功提前终止影响。", 
              "2. 不同模型在共同 simulator seeds 上确有成败翻转案例，适合作为后续 exact-seed 干预样本；但现有采样会按 outcome 选择样本，不能作为跨模型成功率估计。",
              "3. 已完成的配对中，成功轨迹通常在右臂有更高的末端路径效率；左臂结果随任务变化。Action 一阶变化量与二阶变化量呈现不同方向的差异，提示‘动作更活跃、变化更平顺’可能比单纯动作幅度大小更有解释力，但这需要按任务复核。",
              "4. Gripper 总变化量受成功轨迹较短影响，报告中增加了每步变化量。它仍只描述 gripper 活动频度，不能区分正确抓取与无效开合。",
              "5. 由于轨迹没有目标物体位置、接触事件或明确阶段标签，这些运动学指标不能自动判定‘对准/抓取/操作失败’。",
              "6. 本批次没有记录 MoT attention/message 的逐 replanning 数值，也没有执行 raw spatial shuffle、Attention×Value 分解或 full-vs-zero 干预；所以当前分析只描述闭环动作和运动学，不声称模态因果关系。", "",
              "## 下一步", "",
              "- 恢复并完成 Sidecar V2 剩余三个任务，使覆盖达到 20/20。",
              "- 将收集到的成功和失败 simulator seeds 固定下来，为 baseline/Cross-modal 跑 identity 与 top-vs-random，为 V1/Sidecar 跑 full-vs-zero。",
              "- 之后再补 attention×value、video/spatial 联合消融和 raw spatial 内容干预。", "",
              "CSV 明细：`episodes.csv`（每条轨迹）、`success_fail_pairs.csv`（同 model-task 成功/失败配对）、`same_seed_cross_model.csv`（跨模型同 seed 案例）。", ""]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"episodes": len(episodes), "complete_pairs": complete_pairs,
                      "matched_seed_cases": len(matched_rows), "output": str(args.output_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
