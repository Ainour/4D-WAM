"""Episode trajectory recorder for RoboTwin eval.

Enable with env (final dir, usually OSS — same role as FASTWAM_ATTN_VIS_DIR):
  FASTWAM_TRAJ_DIAG_DIR=/mnt/data/oss/.../traj_diag
  FASTWAM_TRAJ_COLLECT_SUCC=30   # keep this many success episodes (0=off)
  FASTWAM_TRAJ_COLLECT_FAIL=30   # keep this many fail episodes (0=off)

During the run, dumps go to NAS staging
  /mnt/data/nas/yangrc/tmp/robotwin_traj_diag/pid*_uuid_*/
and are copied to FASTWAM_TRAJ_DIAG_DIR when the process exits (or quotas are met).
Set FASTWAM_TRAJ_DIAG_NO_STAGING=1 to write the final dir directly.

Per kept episode (under the final dir after flush):
  <dir>/<task>/episodeXXXX_{success|fail}_seedYYYY/traj.npz
  <dir>/<task>/episodeXXXX_{success|fail}_seedYYYY/meta.json
  <dir>/collect_manifest.jsonl
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import shutil
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

ACTION_DIM_DEFAULT = 14  # Aloha dual-arm qpos+gripper
TRAJ_STAGING_ROOT = Path(
    os.environ.get("ROBOTWIN_TRAJ_STAGING", "/mnt/data/nas/yangrc/tmp/robotwin_traj_diag")
)


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "y"}


def _as_1d(x: Any, dim: Optional[int] = None) -> np.ndarray:
    if x is None:
        out = np.zeros((dim or 0,), dtype=np.float32)
        return out
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    if dim is not None and arr.size != dim:
        padded = np.zeros((dim,), dtype=np.float32)
        n = min(dim, arr.size)
        padded[:n] = arr[:n]
        return padded
    return arr


def extract_step_sensors(
    observation: Optional[Dict[str, Any]] = None,
    task_env: Any = None,
) -> Dict[str, np.ndarray]:
    """Pull proprio / EE / gripper from obs dict or live env (cheap robot calls)."""
    proprio = None
    left_ee = None
    right_ee = None
    left_grip = None
    right_grip = None

    if isinstance(observation, dict):
        ja = observation.get("joint_action") or {}
        if "vector" in ja:
            proprio = _as_1d(ja["vector"])
        elif "left_arm" in ja and "right_arm" in ja:
            left = list(np.asarray(ja["left_arm"]).reshape(-1)) + [float(ja.get("left_gripper", 0.0))]
            right = list(np.asarray(ja["right_arm"]).reshape(-1)) + [float(ja.get("right_gripper", 0.0))]
            proprio = _as_1d(left + right)

        ep = observation.get("endpose") or {}
        if ep:
            left_ee = _as_1d(ep.get("left_endpose"), 7)
            right_ee = _as_1d(ep.get("right_endpose"), 7)
            if "left_gripper" in ep:
                left_grip = float(ep["left_gripper"])
            if "right_gripper" in ep:
                right_grip = float(ep["right_gripper"])

    if task_env is not None:
        robot = getattr(task_env, "robot", None)
        if proprio is None and robot is not None:
            try:
                left_reader = getattr(robot, "get_left_arm_real_jointState", None) or robot.get_left_arm_jointState
                right_reader = getattr(robot, "get_right_arm_real_jointState", None) or robot.get_right_arm_jointState
                left_js = list(left_reader())
                right_js = list(right_reader())
                proprio = _as_1d(left_js + right_js)
            except Exception:
                pass
        if left_ee is None:
            try:
                left_ee = _as_1d(task_env.get_arm_pose("left"), 7)
                right_ee = _as_1d(task_env.get_arm_pose("right"), 7)
            except Exception:
                pass
        if left_grip is None and robot is not None:
            try:
                left_grip = float(robot.get_left_gripper_val())
                right_grip = float(robot.get_right_gripper_val())
            except Exception:
                pass

    if proprio is None:
        proprio = np.zeros((ACTION_DIM_DEFAULT,), dtype=np.float32)
    if left_ee is None:
        left_ee = np.zeros((7,), dtype=np.float32)
    if right_ee is None:
        right_ee = np.zeros((7,), dtype=np.float32)
    if left_grip is None:
        left_grip = float(proprio[6]) if proprio.size >= 7 else 0.0
    if right_grip is None:
        right_grip = float(proprio[13]) if proprio.size >= 14 else 0.0

    return {
        "proprio": proprio.astype(np.float32),
        "left_ee": left_ee.astype(np.float32),
        "right_ee": right_ee.astype(np.float32),
        "left_gripper": np.float32(left_grip),
        "right_gripper": np.float32(right_grip),
    }


@dataclass
class _StepRow:
    t: int
    proprio: np.ndarray
    action: np.ndarray
    left_ee: np.ndarray
    right_ee: np.ndarray
    left_gripper: float
    right_gripper: float
    eval_success_so_far: bool
    is_replan: bool
    replan_step: int
    attn_dump_dir: str = ""


@dataclass
class TrajEpisodeRecorder:
    root: Path
    sampling: str = field(default_factory=lambda: os.environ.get("FASTWAM_TRAJ_SAMPLING", "outcome_quota"), kw_only=True)
    target_succ: int = 30
    target_fail: int = 30
    task_name: str = "unknown"
    ckpt: str = ""
    policy_name: str = ""
    kept_succ: int = 0
    kept_fail: int = 0
    _steps: List[_StepRow] = field(default_factory=list)
    _inferences: List[Dict[str, Any]] = field(default_factory=list)
    _eval_context: Dict[str, Any] = field(default_factory=dict)
    _episode_idx: int = 0
    _seed: Optional[int] = None
    _instruction: str = ""
    _active: bool = True
    _manifest_path: Optional[Path] = None
    _final_dir: Optional[Path] = None
    _staging_dir: Optional[Path] = None
    _flushed: bool = False

    def __post_init__(self) -> None:
        if self.sampling not in {"full", "outcome_quota"}:
            raise ValueError("FASTWAM_TRAJ_SAMPLING must be full or outcome_quota")

    @classmethod
    def from_env(cls, default_task: str = "unknown") -> Optional["TrajEpisodeRecorder"]:
        """FASTWAM_TRAJ_DIAG_DIR is the final dir (OSS). Writes go to NAS until flush."""
        final_raw = os.environ.get("FASTWAM_TRAJ_DIAG_DIR") or os.environ.get("TRAJ_DIAG_DIR")
        if not final_raw:
            return None
        succ = int(os.environ.get("FASTWAM_TRAJ_COLLECT_SUCC", "30") or "0")
        fail = int(os.environ.get("FASTWAM_TRAJ_COLLECT_FAIL", "30") or "0")
        if succ <= 0 and fail <= 0 and os.environ.get("FASTWAM_TRAJ_SAMPLING") != "full":
            return None
        final = Path(final_raw)
        staging: Optional[Path] = None
        if _env_flag("FASTWAM_TRAJ_DIAG_NO_STAGING"):
            write_root = final
            write_root.mkdir(parents=True, exist_ok=True)
        else:
            TRAJ_STAGING_ROOT.mkdir(parents=True, exist_ok=True)
            staging = Path(
                tempfile.mkdtemp(
                    prefix=f"pid{os.getpid()}_{uuid.uuid4().hex[:8]}_",
                    dir=str(TRAJ_STAGING_ROOT),
                )
            )
            write_root = staging
        rec = cls(
            root=write_root,
            target_succ=succ,
            target_fail=fail,
            task_name=str(os.environ.get("FASTWAM_TRAJ_TASK", default_task)),
            ckpt=str(os.environ.get("FASTWAM_TRAJ_CKPT", "")),
            policy_name=str(os.environ.get("FASTWAM_TRAJ_POLICY", "")),
            _final_dir=final,
            _staging_dir=staging,
        )
        rec._manifest_path = write_root / "collect_manifest.jsonl"
        if staging is not None:
            atexit.register(rec.flush_to_oss)
        logger.info(
            "Traj diag dump: staging=%s final=%s succ>=%d fail>=%d",
            write_root,
            final,
            succ,
            fail,
        )
        return rec

    def flush_to_oss(self) -> None:
        """Copy the NAS staging tree to FASTWAM_TRAJ_DIAG_DIR, then delete staging."""
        if self._flushed:
            return
        staging = self._staging_dir
        final = self._final_dir
        if staging is None or final is None:
            self._flushed = True
            return
        if not staging.is_dir():
            self._flushed = True
            return
        # Nothing collected.
        if not any(staging.iterdir()):
            shutil.rmtree(staging, ignore_errors=True)
            self._staging_dir = None
            self._flushed = True
            return

        final.mkdir(parents=True, exist_ok=True)
        staging_s = str(staging)
        final_s = str(final)
        for name in os.listdir(staging):
            src = staging / name
            dst = final / name
            if src.is_dir():
                # A later domain must not erase the previous domain's task tree.
                # Refuse duplicate episodes and retain staging for manual recovery.
                for episode in src.iterdir():
                    if (dst / episode.name).exists():
                        raise FileExistsError(f"Trajectory destination already exists: {dst / episode.name}; use a unique run root")
                shutil.copytree(src, dst, dirs_exist_ok=True)
            elif src.is_file():
                if name == "collect_manifest.jsonl" and dst.is_file():
                    with open(src, "r", encoding="utf-8") as f:
                        extra = f.read()
                    with open(dst, "a", encoding="utf-8") as f:
                        if extra and not extra.startswith("\n") and dst.stat().st_size > 0:
                            f.write("\n")
                        f.write(extra)
                else:
                    shutil.copy2(src, dst)

        man_final = final / "collect_manifest.jsonl"
        if man_final.is_file():
            lines_out = []
            with open(man_final, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    traj_dir = rec.get("traj_dir")
                    if isinstance(traj_dir, str) and staging_s in traj_dir:
                        rec["traj_dir"] = traj_dir.replace(staging_s, final_s)
                    rec["traj_root"] = final_s
                    lines_out.append(json.dumps(rec, ensure_ascii=False))
            with open(man_final, "w", encoding="utf-8") as f:
                f.write("\n".join(lines_out) + ("\n" if lines_out else ""))

        shutil.rmtree(staging, ignore_errors=True)
        self._staging_dir = None
        self.root = final
        self._manifest_path = man_final
        self._flushed = True
        logger.info("Flushed traj diag NAS staging -> OSS and removed NAS copy: %s", final)

    @property
    def active(self) -> bool:
        return self._active and (self.sampling == "full" or self.target_succ > 0 or self.target_fail > 0)

    def quotas_met(self) -> bool:
        if self.sampling == "full":
            return False  # Never shorten the benchmark in full-population mode.
        if not self.active:
            return False
        ok_s = self.kept_succ >= self.target_succ if self.target_succ > 0 else True
        ok_f = self.kept_fail >= self.target_fail if self.target_fail > 0 else True
        return ok_s and ok_f

    def begin_episode(
        self,
        episode_idx: int,
        seed: Optional[int] = None,
        instruction: str = "",
        task_name: Optional[str] = None,
    ) -> None:
        self._steps = []
        self._inferences = []
        self._eval_context = {}
        self._episode_idx = int(episode_idx)
        self._seed = seed
        self._instruction = str(instruction or "")
        if task_name:
            self.task_name = str(task_name)

    def set_eval_context(self, *, seed: int, domain: str, instruction: str, step_limit: int) -> None:
        """Called by the simulator after reset, using the actual accepted scene seed."""
        self._seed = int(seed)
        self._instruction = str(instruction)
        self._eval_context = {"domain": str(domain), "step_limit": int(step_limit),
                              "seed_source": "simulator", "sampling": self.sampling}

    def record_inference(self, payload: Dict[str, Any]) -> None:
        if self.active:
            self._inferences.append(payload)

    def set_context(self, *, instruction: Optional[str] = None, task_name: Optional[str] = None) -> None:
        if instruction is not None:
            self._instruction = str(instruction)
        if task_name:
            new_task = str(task_name)
            if new_task != self.task_name:
                # New RoboTwin task in the same process: refresh per-task quotas.
                self.task_name = new_task
                self.kept_succ = 0
                self.kept_fail = 0
                logger.info(
                    "Traj diag task -> %s; reset quotas succ/%d fail/%d",
                    new_task,
                    self.target_succ,
                    self.target_fail,
                )
            else:
                self.task_name = new_task

    def record_step(
        self,
        *,
        t: int,
        action: np.ndarray,
        sensors: Dict[str, np.ndarray],
        eval_success_so_far: bool = False,
        is_replan: bool = False,
        replan_step: int = 0,
        attn_dump_dir: str = "",
    ) -> None:
        if not self.active:
            return
        act = _as_1d(action, dim=int(sensors["proprio"].size) if sensors["proprio"].size else None)
        self._steps.append(
            _StepRow(
                t=int(t),
                proprio=np.asarray(sensors["proprio"], dtype=np.float32),
                action=act.astype(np.float32),
                left_ee=np.asarray(sensors["left_ee"], dtype=np.float32),
                right_ee=np.asarray(sensors["right_ee"], dtype=np.float32),
                left_gripper=float(sensors["left_gripper"]),
                right_gripper=float(sensors["right_gripper"]),
                eval_success_so_far=bool(eval_success_so_far),
                is_replan=bool(is_replan),
                replan_step=int(replan_step),
                attn_dump_dir=str(attn_dump_dir or ""),
            )
        )

    def finalize_episode(self, success: bool, extra_meta: Optional[Dict[str, Any]] = None) -> bool:
        """Save or drop episode. Returns True if quotas are now met."""
        if not self.active:
            return False

        need_s = self.kept_succ < self.target_succ if self.target_succ > 0 else False
        need_f = self.kept_fail < self.target_fail if self.target_fail > 0 else False
        keep = self.sampling == "full" or (success and need_s) or ((not success) and need_f)

        label = "success" if success else "fail"
        ep = self._episode_idx
        seed = self._seed if self._seed is not None else -1
        n_steps = len(self._steps)

        record: Dict[str, Any] = {
            "episode_idx": ep,
            "seed": seed,
            "success": bool(success),
            "kept": bool(keep),
            "n_steps": n_steps,
            "task": self.task_name,
            "kept_succ": self.kept_succ,
            "kept_fail": self.kept_fail,
            "target_succ": self.target_succ,
            "target_fail": self.target_fail,
            "traj_dir": None,
            **self._eval_context,
        }

        if keep and n_steps > 0:
            out_dir = (
                self.root
                / self.task_name
                / f"episode{ep:04d}_{self._eval_context.get('domain', 'unknown')}_{label}_seed{int(seed)}"
            )
            if out_dir.exists():
                raise FileExistsError(f"Refusing to overwrite trajectory episode: {out_dir}")
            out_dir.mkdir(parents=True, exist_ok=True)

            payload = self._stack_steps()
            np.savez_compressed(out_dir / "traj.npz", **payload)

            meta = {
                "episode_idx": ep,
                "seed": seed,
                "success": bool(success),
                "n_steps": n_steps,
                "task": self.task_name,
                "instruction": self._instruction,
                "ckpt": self.ckpt,
                "policy_name": self.policy_name,
                "keys": sorted(payload.keys()),
                "schema_version": 2,
                "sampling": self.sampling,
                **self._eval_context,
            }
            if extra_meta:
                meta.update(extra_meta)
            with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
            if self._inferences:
                with open(out_dir / "mechanism.json", "w", encoding="utf-8") as f:
                    json.dump(self._inferences, f, ensure_ascii=False)

            if success:
                self.kept_succ += 1
            else:
                self.kept_fail += 1

            record["kept_succ"] = self.kept_succ
            record["kept_fail"] = self.kept_fail
            record["traj_dir"] = str(out_dir)
            logger.info(
                "Traj dump ep=%04d success=%s steps=%d | succ %d/%d fail %d/%d -> %s",
                ep,
                success,
                n_steps,
                self.kept_succ,
                self.target_succ,
                self.kept_fail,
                self.target_fail,
                out_dir,
            )
        else:
            logger.info(
                "Traj skip ep=%04d success=%s steps=%d (quota full or empty)",
                ep,
                success,
                n_steps,
            )

        if self._manifest_path is not None:
            with open(self._manifest_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        self._steps = []
        self._inferences = []
        return self.quotas_met()

    def _stack_steps(self) -> Dict[str, np.ndarray]:
        rows = self._steps
        # Pad proprio/action to common dim
        p_dim = max(int(r.proprio.size) for r in rows)
        a_dim = max(int(r.action.size) for r in rows)
        T = len(rows)
        proprio = np.zeros((T, p_dim), dtype=np.float32)
        action = np.zeros((T, a_dim), dtype=np.float32)
        left_ee = np.zeros((T, 7), dtype=np.float32)
        right_ee = np.zeros((T, 7), dtype=np.float32)
        left_g = np.zeros((T,), dtype=np.float32)
        right_g = np.zeros((T,), dtype=np.float32)
        t_arr = np.zeros((T,), dtype=np.int32)
        succ = np.zeros((T,), dtype=np.bool_)
        is_replan = np.zeros((T,), dtype=np.bool_)
        replan_step = np.zeros((T,), dtype=np.int32)
        attn_dirs: List[str] = []

        for i, r in enumerate(rows):
            t_arr[i] = r.t
            proprio[i, : r.proprio.size] = r.proprio
            action[i, : r.action.size] = r.action
            left_ee[i, : min(7, r.left_ee.size)] = r.left_ee[:7]
            right_ee[i, : min(7, r.right_ee.size)] = r.right_ee[:7]
            left_g[i] = r.left_gripper
            right_g[i] = r.right_gripper
            succ[i] = r.eval_success_so_far
            is_replan[i] = r.is_replan
            replan_step[i] = r.replan_step
            attn_dirs.append(r.attn_dump_dir)

        # Derived kinematics for offline stage heuristics
        ee_mid = 0.5 * (left_ee[:, :3] + right_ee[:, :3])
        ee_vel = np.zeros_like(ee_mid)
        if T > 1:
            ee_vel[1:] = ee_mid[1:] - ee_mid[:-1]
        ee_speed = np.linalg.norm(ee_vel, axis=-1).astype(np.float32)
        grip_mean = 0.5 * (left_g + right_g)
        grip_delta = np.zeros_like(grip_mean)
        if T > 1:
            grip_delta[1:] = grip_mean[1:] - grip_mean[:-1]

        return {
            "t": t_arr,
            "proprio": proprio,
            "action": action,
            "left_ee": left_ee,
            "right_ee": right_ee,
            "left_gripper": left_g,
            "right_gripper": right_g,
            "eval_success_so_far": succ,
            "is_replan": is_replan,
            "replan_step": replan_step,
            "ee_mid_xyz": ee_mid.astype(np.float32),
            "ee_speed": ee_speed,
            "gripper_mean": grip_mean.astype(np.float32),
            "gripper_delta": grip_delta.astype(np.float32),
            "attn_dump_dir": np.asarray(attn_dirs, dtype=object),
        }


def list_traj_episodes(root: Path, task: Optional[str] = None) -> List[Path]:
    root = Path(root)
    if task:
        bases = [root / task] if (root / task).is_dir() else []
    else:
        bases = [p for p in root.iterdir() if p.is_dir()]
        if (root / "traj.npz").is_file():
            return [root]
    out: List[Path] = []
    for base in bases:
        for p in sorted(base.iterdir()):
            if p.is_dir() and (p / "traj.npz").is_file():
                out.append(p)
    return out


def load_episode(ep_dir: Path) -> Dict[str, Any]:
    ep_dir = Path(ep_dir)
    data = dict(np.load(ep_dir / "traj.npz", allow_pickle=True))
    meta_path = ep_dir / "meta.json"
    meta = {}
    if meta_path.is_file():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    data["_meta"] = meta
    data["_dir"] = str(ep_dir)
    data["_success"] = bool(meta.get("success", "success" in ep_dir.name))
    return data
