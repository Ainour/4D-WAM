import atexit
import inspect
import json
import logging
import os
import shutil
import sys
import tempfile
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fastwam.datasets.lerobot.processors.fastwam_processor_yrc import FastWAMProcessor
from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from fastwam.diagnostics.traj_dump import TrajEpisodeRecorder, extract_step_sensors

logger = logging.getLogger(__name__)

# Attn dumps (png/json) are written here first, then flushed to FASTWAM_ATTN_VIS_DIR.
# Avoids broken/partial writes on ossfs under concurrent multi-experiment runs.
ATTN_STAGING_ROOT = Path(
    os.environ.get("ROBOTWIN_ATTN_STAGING", "/mnt/data/nas/yangrc/tmp/robotwin_attn_collect")
)


def _is_none_like(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in {"", "none", "null"}
    return False


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y"}:
            return True
        if lowered in {"0", "false", "no", "n"}:
            return False
    raise ValueError(f"Cannot parse bool value: {value}")


def _parse_optional_int(value: Any) -> Optional[int]:
    if _is_none_like(value):
        return None
    return int(value)


def _parse_optional_float(value: Any) -> Optional[float]:
    if _is_none_like(value):
        return None
    return float(value)


def _normalize_mixed_precision(mixed_precision: str) -> str:
    key = str(mixed_precision).strip().lower()
    if key not in {"no", "fp16", "bf16"}:
        raise ValueError(
            f"Unsupported mixed_precision: {mixed_precision}. "
            "Expected one of: ['no', 'fp16', 'bf16']."
        )
    return key


def _mixed_precision_to_model_dtype(mixed_precision: str) -> torch.dtype:
    precision = _normalize_mixed_precision(mixed_precision)
    if precision == "no":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    return torch.bfloat16


def _resolve_sim_cfg_name(sim_cfg_path: Optional[str], sim_cfg_name: Optional[str]) -> str:
    configs_root = (PROJECT_ROOT / "configs").resolve()
    if not _is_none_like(sim_cfg_path):
        cfg_path = Path(str(sim_cfg_path)).expanduser().resolve()
        try:
            relative = cfg_path.relative_to(configs_root)
        except ValueError as exc:
            raise ValueError(
                f"`sim_cfg_path` must be under {configs_root}, got: {cfg_path}"
            ) from exc
        return relative.as_posix()

    if _is_none_like(sim_cfg_name):
        return "sim_robotwin.yaml"
    return str(sim_cfg_name)


def _compose_sim_cfg(
    sim_cfg_path: Optional[str],
    sim_cfg_name: Optional[str],
    sim_task: Optional[str],
    sim_hydra_overrides: Optional[Any] = None,
) -> DictConfig:
    config_name = _resolve_sim_cfg_name(sim_cfg_path=sim_cfg_path, sim_cfg_name=sim_cfg_name)
    configs_root = (PROJECT_ROOT / "configs").resolve()
    overrides: list[str] = []
    if not _is_none_like(sim_task):
        overrides.append(f"task={str(sim_task)}")

    # Forward model.* (etc.) overrides from eval_robotwin_single_yrc.py
    extra = sim_hydra_overrides
    if isinstance(extra, str) and extra.strip():
        import json

        extra = json.loads(extra)
    if isinstance(extra, (list, tuple)):
        overrides.extend(str(x) for x in extra if str(x).strip())

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()

    with initialize_config_dir(version_base="1.3", config_dir=str(configs_root)):
        cfg = compose(config_name=config_name, overrides=overrides)
    return cfg


def _resolve_dataset_stats_path(dataset_stats_path: Optional[str]) -> Path:
    if _is_none_like(dataset_stats_path):
        raise FileNotFoundError(
            "`dataset_stats_path` is required. "
            "Please pass it from eval entrypoint overrides."
        )
    resolved = Path(str(dataset_stats_path)).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Dataset stats path not found: {resolved}")
    return resolved


def _resize_rgb(image: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    pil_image = Image.fromarray(image.astype(np.uint8), mode="RGB")
    resized = pil_image.resize(size_wh, resample=Image.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


class WorldActionRobotWinPolicy:
    def __init__(
        self,
        model_cfg: DictConfig,
        processor_cfg: DictConfig,
        checkpoint_path: str,
        dataset_stats_path: Path,
        device: str,
        model_dtype: torch.dtype,
        action_horizon: int,
        replan_steps: int,
        num_inference_steps: int,
        sigma_shift: Optional[float],
        seed: Optional[int],
        text_cfg_scale: float,
        negative_prompt: str,
        rand_device: str,
        tiled: bool,
        timing_enabled: bool,
        num_video_frames: int,
    ) -> None:
        model_cfg_copy = OmegaConf.create(OmegaConf.to_container(model_cfg, resolve=True))
        model_cfg_copy.load_text_encoder = True

        self.model = instantiate(model_cfg_copy, model_dtype=model_dtype, device=device)
        self.model.load_checkpoint(checkpoint_path)
        self.model = self.model.to(device).eval()

        self.processor: FastWAMProcessor = instantiate(processor_cfg).eval()
        dataset_stats = load_dataset_stats_from_json(str(dataset_stats_path))
        self.processor.set_normalizer_from_stats(dataset_stats)

        self.action_horizon = int(action_horizon)
        self.replan_steps = int(max(1, min(replan_steps, action_horizon)))
        self.num_inference_steps = int(num_inference_steps)
        self.sigma_shift = sigma_shift
        self.seed = seed
        self.text_cfg_scale = float(text_cfg_scale)
        self.negative_prompt = str(negative_prompt)
        self.rand_device = str(rand_device)
        self.tiled = bool(tiled)
        self.timing_enabled = bool(timing_enabled)
        self._num_video_frames = int(num_video_frames)

        self.pending_actions: deque[np.ndarray] = deque()
        self.episode_count = 0
        self.step_count = 0
        self._timing_rollout = {"infer_s": 0.0, "sim_s": 0.0}
        # Attention collection quotas (env): stop once both targets are met.
        self._attn_target_succ = int(os.environ.get("FASTWAM_ATTN_COLLECT_SUCC", "0") or "0")
        self._attn_target_fail = int(os.environ.get("FASTWAM_ATTN_COLLECT_FAIL", "0") or "0")
        self._attn_kept_succ = 0
        self._attn_kept_fail = 0
        self._attn_last_dump_dir: Optional[str] = None
        self._attn_last_vis_tag: Optional[str] = None
        self._attn_ep_dump_dirs: list = []
        self._attn_manifest_path: Optional[str] = None
        self._attn_vis_final_dir: Optional[str] = None
        self._attn_vis_staging_dir: Optional[str] = None
        self._attn_vis_flushed = False
        self._setup_attn_vis_staging()
        if self._attn_target_succ > 0 or self._attn_target_fail > 0:
            root = os.environ.get("FASTWAM_ATTN_VIS_DIR") or os.environ.get("ATTN_VIS_DIR")
            if root:
                self._attn_manifest_path = os.path.join(root, "collect_manifest.jsonl")
                logger.info(
                    "Attn collect quotas: succ>=%d fail>=%d (manifest=%s)",
                    self._attn_target_succ,
                    self._attn_target_fail,
                    self._attn_manifest_path,
                )

        # Process diagnostics. FASTWAM_TRAJ_DIAG_DIR is the OSS final dir;
        # writes stay on NAS until process exit (see TrajEpisodeRecorder).
        self._traj_recorder: Optional[TrajEpisodeRecorder] = TrajEpisodeRecorder.from_env()
        self._mechanism_enabled = os.environ.get("FASTWAM_MECHANISM_DIAG", "0") == "1"
        self._mechanism_intervention = os.environ.get("FASTWAM_DIAG_INTERVENTION", "none")
        if (self._mechanism_enabled or self._mechanism_intervention != "none") and self._traj_recorder is None:
            raise ValueError("Mechanism diagnostics/interventions require FASTWAM_TRAJ_DIAG_DIR for provenance")
        if self._traj_recorder is not None and not self._traj_recorder.ckpt:
            self._traj_recorder.ckpt = str(checkpoint_path)

        logger.info(
            "Initialized WorldActionRobotWinPolicy | ckpt=%s | stats=%s | horizon=%d | replan=%d",
            checkpoint_path,
            dataset_stats_path,
            self.action_horizon,
            self.replan_steps,
        )

    def _normalize_state(self, state: np.ndarray) -> torch.Tensor:
        state_meta = self.processor.shape_meta["state"]
        if len(state_meta) != 1:
            raise ValueError("Expected exactly one merged state key in shape_meta['state'].")
        state_key = state_meta[0]["key"]

        state_batch = {"state": {state_key: torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)}}
        state_batch = self.processor.action_state_transform(state_batch)
        state_batch = self.processor.normalizer.forward(state_batch)
        return state_batch["state"][state_key]

    def _denormalize_action(self, action: torch.Tensor) -> np.ndarray:
        if action.ndim == 2:
            action = action.unsqueeze(0)
        if action.ndim != 3:
            raise ValueError(f"Expected action tensor [B,T,D], got {tuple(action.shape)}")

        action_meta = self.processor.shape_meta["action"]
        if len(action_meta) != 1:
            raise ValueError("Expected exactly one merged action key in shape_meta['action'].")

        action_key = action_meta[0]["key"]
        normalizer = self.processor.normalizer.normalizers["action"][action_key]
        denorm = normalizer.backward(action.to(dtype=torch.float32, device="cpu"))
        return denorm.numpy()

    def _build_robotwin_image_tensor(self, observation: Dict[str, Any]) -> torch.Tensor:
        obs_data = observation["observation"]
        head = _resize_rgb(obs_data["head_camera"]["rgb"], (320, 256))
        left = _resize_rgb(obs_data["left_camera"]["rgb"], (160, 128))
        right = _resize_rgb(obs_data["right_camera"]["rgb"], (160, 128))
        bottom = np.concatenate([left, right], axis=1)
        image = np.concatenate([head, bottom], axis=0)  # [384, 320, 3]

        image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(
            device=self.model.device,
            dtype=self.model.torch_dtype,
        )
        image_tensor = image_tensor * (2.0 / 255.0) - 1.0
        
        processed_vggt_images = self.processor.load_and_preprocess_images(torch.from_numpy(obs_data["head_camera"]["rgb"]).permute(2, 0, 1).unsqueeze(0)).to(device=self.model.device, dtype=self.model.torch_dtype)
        
        # filepath = "/mnt/data/nas/yangrc/project/FastWAM/yrc_camera/a.png"
        # from PIL import Image
        # rgb_array = obs_data['head_camera']['rgb']  # [H, W, 3] uint8
        # img = Image.fromarray(rgb_array, 'RGB')
        # img.save(filepath)
        # print(obs_data['head_camera']['rgb'].shape)
        return image_tensor, processed_vggt_images

    def _infer_action_accepts(self, name: str) -> bool:
        """True if ``model.infer_action`` accepts ``name`` (incl. **kwargs wrappers)."""
        method = self.model.infer_action
        try:
            sig = inspect.signature(method)
        except (TypeError, ValueError):
            return False
        if name in sig.parameters:
            return True
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if not has_var_kw:
            return False
        # Transparent *args/**kwargs override (GeoHAT / ASFuse / Spotlight): find a
        # concrete signature on the MRO that lists ``name``.
        for cls in type(self.model).mro():
            raw = cls.__dict__.get("infer_action")
            if raw is None:
                continue
            if isinstance(raw, (staticmethod, classmethod)):
                raw = raw.__func__
            try:
                csig = inspect.signature(raw)
            except (TypeError, ValueError):
                continue
            if name in csig.parameters:
                return True
        return False

    def _infer_action_chunk(self, observation: Dict[str, Any], instruction: str) -> np.ndarray:
        image_tensor, processed_vggt_images = self._build_robotwin_image_tensor(observation)
        state_vector = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
        proprio = self._normalize_state(state_vector)

        prompt = DEFAULT_PROMPT.format(task=instruction)
        infer_kwargs = {
            "prompt": prompt,
            "input_image": image_tensor,
            "action_horizon": self.action_horizon,
            "proprio": proprio,
            "negative_prompt": self.negative_prompt,
            "text_cfg_scale": self.text_cfg_scale,
            "num_inference_steps": self.num_inference_steps,
            "sigma_shift": self.sigma_shift,
            "seed": self.seed,
            "rand_device": self.rand_device,
            "tiled": self.tiled,
        }
        # VGGT / spatial models need vggt_image_is_pad; Joint needs num_video_frames.
        # GeoHAT / ASFuse / Spotlight wrap infer_action as (*args, **kwargs), so a
        # direct signature check misses the parent params — walk the MRO.
        if self._infer_action_accepts("vggt_image_is_pad"):
            infer_kwargs["vggt_image_is_pad"] = processed_vggt_images
        if (
            os.environ.get("FASTWAM_DEFORMABLE_ATTN_DIR")
            and self._infer_action_accepts("deformable_attn_image")
        ):
            # Keep the attention overlay tied to the actual head-camera sensor
            # frame, rather than recropping the three-camera model mosaic.
            infer_kwargs["deformable_attn_image"] = observation["observation"]["head_camera"]["rgb"]
            infer_kwargs["deformable_attn_image_source"] = "raw_head_camera_observation"
        if self._infer_action_accepts("num_video_frames"):
            infer_kwargs["num_video_frames"] = int(self._num_video_frames)
        # Attention vis lives on infer_action (env: FASTWAM_ATTN_VIS_DIR).
        # FIRST_REPLAN_ONLY=1 → only episode first replan; 0 → every replan (episode frame).
        vis_root = os.environ.get("FASTWAM_ATTN_VIS_DIR") or os.environ.get("ATTN_VIS_DIR")
        if vis_root:
            if self.attn_collection_complete():
                infer_kwargs["enable_attn_vis"] = False
            else:
                first_only = os.environ.get("FASTWAM_ATTN_VIS_FIRST_REPLAN_ONLY", "1") == "1"
                if (not first_only) or self.step_count == 0:
                    vis_tag = f"ep{self.episode_count:04d}_r{self.step_count:04d}"
                    infer_kwargs["vis_tag"] = vis_tag
                    self._attn_last_vis_tag = vis_tag
                    self._attn_last_dump_dir = os.path.join(vis_root, f"infer_action_{vis_tag}")
                    self._attn_ep_dump_dirs.append(self._attn_last_dump_dir)
                else:
                    infer_kwargs["enable_attn_vis"] = False
        infer_t0 = time.perf_counter() if self.timing_enabled else 0.0
        with torch.no_grad():
            if self._mechanism_enabled or self._mechanism_intervention != "none":
                from fastwam.diagnostics.mechanism import MechanismRecorder
                layer_text = os.environ.get("FASTWAM_DIAG_LAYERS", "0,14,29")
                layers = None if layer_text == "all" else [int(v) for v in layer_text.split(",")]
                with MechanismRecorder(self.model, intervention=self._mechanism_intervention, layers=layers) as diag:
                    pred = self.model.infer_action(**infer_kwargs)
                self._traj_recorder.record_inference(diag.payload(step=self.step_count))
            else:
                pred = self.model.infer_action(**infer_kwargs)
        if self.timing_enabled:
            self._timing_rollout["infer_s"] += time.perf_counter() - infer_t0

        action_tensor = pred["action"]  # [T, D]
        action_chunk = self._denormalize_action(action_tensor)[0]  # [T, D]
        return action_chunk

    def _setup_attn_vis_staging(self) -> None:
        """Redirect FASTWAM_ATTN_VIS_DIR to a unique local tmp dir; flush to final later.

        Concurrent experiments each get an exclusive mkdtemp under ROBOTWIN_ATTN_STAGING.
        Set FASTWAM_ATTN_VIS_NO_STAGING=1 to write directly to FASTWAM_ATTN_VIS_DIR.
        """
        final_root = os.environ.get("FASTWAM_ATTN_VIS_DIR") or os.environ.get("ATTN_VIS_DIR")
        if not final_root:
            return
        no_staging = os.environ.get("FASTWAM_ATTN_VIS_NO_STAGING", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "y",
        }
        if no_staging:
            self._attn_vis_final_dir = final_root
            return

        ATTN_STAGING_ROOT.mkdir(parents=True, exist_ok=True)
        staging = tempfile.mkdtemp(
            prefix=f"pid{os.getpid()}_{uuid.uuid4().hex[:8]}_",
            dir=str(ATTN_STAGING_ROOT),
        )
        self._attn_vis_final_dir = final_root
        self._attn_vis_staging_dir = staging
        os.environ["FASTWAM_ATTN_VIS_DIR"] = staging
        os.environ["ATTN_VIS_DIR"] = staging
        atexit.register(self._flush_attn_vis_to_final)
        logger.info("Attn vis staging enabled: %s -> final %s", staging, final_root)

    def _flush_attn_vis_to_final(self) -> None:
        """Copy staged attn dumps (and manifest) to the original FASTWAM_ATTN_VIS_DIR."""
        if self._attn_vis_flushed:
            return
        staging = self._attn_vis_staging_dir
        final = self._attn_vis_final_dir
        if not staging or not final:
            self._attn_vis_flushed = True
            return
        if not os.path.isdir(staging):
            self._attn_vis_flushed = True
            return

        os.makedirs(final, exist_ok=True)
        for name in os.listdir(staging):
            src = os.path.join(staging, name)
            dst = os.path.join(final, name)
            if os.path.isdir(src):
                if os.path.isdir(dst):
                    shutil.rmtree(dst, ignore_errors=True)
                shutil.copytree(src, dst)
            elif os.path.isfile(src):
                shutil.copy2(src, dst)

        man_final = os.path.join(final, "collect_manifest.jsonl")
        if os.path.isfile(man_final):
            lines_out = []
            with open(man_final, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    rec["dump_dirs"] = [
                        (d.replace(staging, final) if isinstance(d, str) else d)
                        for d in rec.get("dump_dirs", [])
                    ]
                    rec["vis_root"] = final
                    lines_out.append(json.dumps(rec, ensure_ascii=False))
            with open(man_final, "w", encoding="utf-8") as f:
                f.write("\n".join(lines_out) + ("\n" if lines_out else ""))

        shutil.rmtree(staging, ignore_errors=True)
        os.environ["FASTWAM_ATTN_VIS_DIR"] = final
        os.environ["ATTN_VIS_DIR"] = final
        if self._attn_manifest_path:
            self._attn_manifest_path = man_final
        self._attn_vis_staging_dir = None
        self._attn_vis_flushed = True
        logger.info("Flushed attn vis staging -> final: %s", final)

    def attn_collection_complete(self) -> bool:
        if self._attn_target_succ <= 0 and self._attn_target_fail <= 0:
            return False
        return (
            self._attn_kept_succ >= self._attn_target_succ
            and self._attn_kept_fail >= self._attn_target_fail
        )

    def report_episode_result(self, success: bool) -> bool:
        """Finalize traj dump (if enabled) and label attn dumps by success/fail.

        Returns True when every active collector (attn and/or traj) has met quotas.
        Traj files stay on NAS until process exit, then flush to OSS.
        """
        traj_active = self._traj_recorder is not None and self._traj_recorder.active
        if traj_active:
            self._traj_recorder.finalize_episode(
                success=bool(success),
                extra_meta={"episode_count": int(self.episode_count),
                            "intervention": self._mechanism_intervention,
                            "policy_seed": self.seed,
                            "num_inference_steps": self.num_inference_steps,
                            "replan_steps": self.replan_steps,
                            "action_horizon": self.action_horizon},
            )

        attn_active = self._attn_target_succ > 0 or self._attn_target_fail > 0
        if not attn_active:
            return bool(traj_active and self._traj_recorder.quotas_met())

        ep = int(self.episode_count)
        vis_tag = self._attn_last_vis_tag
        dump_dirs = list(self._attn_ep_dump_dirs)
        self._attn_last_dump_dir = None
        self._attn_last_vis_tag = None
        self._attn_ep_dump_dirs = []

        # Also pick up any matching dirs on disk (robust to missed bookkeeping).
        vis_root = os.environ.get("FASTWAM_ATTN_VIS_DIR") or os.environ.get("ATTN_VIS_DIR")
        if vis_root and os.path.isdir(vis_root):
            prefix = f"infer_action_ep{ep:04d}_r"
            for name in os.listdir(vis_root):
                path = os.path.join(vis_root, name)
                if not os.path.isdir(path):
                    continue
                if name.startswith(prefix) and not name.endswith("_success") and not name.endswith("_fail"):
                    if path not in dump_dirs:
                        dump_dirs.append(path)

        need_succ = self._attn_kept_succ < self._attn_target_succ
        need_fail = self._attn_kept_fail < self._attn_target_fail
        keep = (success and need_succ) or ((not success) and need_fail)

        labeled_dirs = []
        label = "success" if success else "fail"
        for dump_dir in dump_dirs:
            if not dump_dir or not os.path.isdir(dump_dir):
                continue
            if keep:
                labeled = f"{dump_dir}_{label}"
                if os.path.exists(labeled):
                    shutil.rmtree(labeled, ignore_errors=True)
                os.rename(dump_dir, labeled)
                labeled_dirs.append(labeled)
            else:
                shutil.rmtree(dump_dir, ignore_errors=True)

        if keep:
            if success:
                self._attn_kept_succ += 1
            else:
                self._attn_kept_fail += 1

        record = {
            "episode_count": ep,
            "vis_tag": vis_tag,
            "success": bool(success),
            "kept": bool(keep),
            "n_dumps": len(labeled_dirs) if keep else 0,
            "dump_dirs": labeled_dirs if keep else [],
            "kept_succ": self._attn_kept_succ,
            "kept_fail": self._attn_kept_fail,
            "target_succ": self._attn_target_succ,
            "target_fail": self._attn_target_fail,
        }
        if self._attn_manifest_path:
            os.makedirs(os.path.dirname(self._attn_manifest_path) or ".", exist_ok=True)
            with open(self._attn_manifest_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        logger.info(
            "Attn collect ep=%04d success=%s kept=%s dumps=%d | succ %d/%d fail %d/%d",
            ep,
            success,
            keep,
            len(labeled_dirs) if keep else 0,
            self._attn_kept_succ,
            self._attn_target_succ,
            self._attn_kept_fail,
            self._attn_target_fail,
        )
        done = self.attn_collection_complete()
        if done:
            self._flush_attn_vis_to_final()
        traj_done = (not traj_active) or self._traj_recorder.quotas_met()
        return bool(done and traj_done)

    def _fill_action_queue(self, observation: Dict[str, Any], instruction: str) -> None:
        action_chunk = self._infer_action_chunk(observation=observation, instruction=instruction)
        n_exec = min(self.replan_steps, action_chunk.shape[0])
        for i in range(n_exec):
            self.pending_actions.append(np.asarray(action_chunk[i], dtype=np.float32))

    def should_request_observation(self) -> bool:
        return not self.pending_actions

    def step(self, task_env, observation: Optional[Dict[str, Any]]) -> None:
        is_replan = not self.pending_actions
        replan_step = int(self.step_count) if is_replan else -1
        if not self.pending_actions:
            if observation is None:
                raise ValueError(
                    "Observation is required when action queue is empty "
                    "(replan step for fastwam)."
                )
            instruction = task_env.get_instruction()
            if self._traj_recorder is not None and self._traj_recorder.active:
                task_name = None
                try:
                    task_name = getattr(task_env, "task_name", None) or getattr(
                        task_env, "name", None
                    )
                except Exception:
                    task_name = None
                self._traj_recorder.set_context(
                    instruction=str(instruction or ""),
                    task_name=str(task_name) if task_name else None,
                )
            self._fill_action_queue(observation=observation, instruction=instruction)

        if not self.pending_actions:
            logger.warning("No action generated; skip current eval step.")
            return

        action = self.pending_actions.popleft()
        sim_t0 = time.perf_counter() if self.timing_enabled else 0.0
        task_env.take_action(action, action_type="qpos")
        if self.timing_enabled:
            self._timing_rollout["sim_s"] += time.perf_counter() - sim_t0

        if self._traj_recorder is not None and self._traj_recorder.active:
            # The observation precedes take_action and may be omitted between
            # replans. Read all recorded robot sensors at the same post-action time.
            sensors = extract_step_sensors(observation=None, task_env=task_env)
            attn_dir = ""
            if is_replan and self._attn_last_dump_dir:
                attn_dir = str(self._attn_last_dump_dir)
            try:
                eval_succ = bool(getattr(task_env, "eval_success", False))
            except Exception:
                eval_succ = False
            self._traj_recorder.record_step(
                t=int(self.step_count),
                action=np.asarray(action, dtype=np.float32),
                sensors=sensors,
                eval_success_so_far=eval_succ,
                is_replan=bool(is_replan),
                replan_step=int(replan_step) if is_replan else -1,
                attn_dump_dir=attn_dir,
            )

        self.step_count += 1

    def reset_timing_rollout(self) -> None:
        self._timing_rollout["infer_s"] = 0.0
        self._timing_rollout["sim_s"] = 0.0

    def set_eval_context(self, **context) -> None:
        if self._traj_recorder is not None:
            self._traj_recorder.set_eval_context(**context)

    def allow_collection_early_stop(self) -> bool:
        return self._traj_recorder is None or self._traj_recorder.sampling != "full"

    def get_timing_rollout(self) -> Dict[str, float]:
        return {
            "infer_s": float(self._timing_rollout["infer_s"]),
            "sim_s": float(self._timing_rollout["sim_s"]),
        }

    def reset(self) -> None:
        self.pending_actions.clear()
        self.episode_count += 1
        self.step_count = 0
        self._attn_ep_dump_dirs = []
        self._attn_last_dump_dir = None
        self._attn_last_vis_tag = None
        self.reset_timing_rollout()
        if self._traj_recorder is not None and self._traj_recorder.active:
            seed = None
            try:
                seed_raw = os.environ.get("FASTWAM_TRAJ_SEED")
                if seed_raw is not None and str(seed_raw).strip() != "":
                    seed = int(seed_raw)
            except Exception:
                seed = None
            self._traj_recorder.begin_episode(
                episode_idx=int(self.episode_count),
                seed=seed,
                instruction="",
                task_name=self._traj_recorder.task_name,
            )
        # AVA variant: clear recurrent visual belief between episodes.
        if hasattr(self.model, "reset_ava_state"):
            self.model.reset_ava_state()
        # AVA variant: clear recurrent visual belief between episodes.
        if hasattr(self.model, "reset_ava_state"):
            self.model.reset_ava_state()


def encode_obs(observation: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    return observation


def get_model(usr_args: Dict[str, Any]):
    sim_cfg_path = usr_args.get("sim_cfg_path")
    sim_cfg_name = usr_args.get("sim_cfg_name")
    sim_task = usr_args.get("sim_task")
    cfg = _compose_sim_cfg(
        sim_cfg_path=sim_cfg_path,
        sim_cfg_name=sim_cfg_name,
        sim_task=sim_task,
        sim_hydra_overrides=usr_args.get("sim_hydra_overrides"),
    )

    checkpoint_path = usr_args.get("ckpt_setting")
    if _is_none_like(checkpoint_path):
        raise ValueError("`ckpt_setting` is required and must be a valid checkpoint path.")

    device = str(usr_args.get("device") or cfg.EVALUATION.get("device") or "cuda")
    if device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA is unavailable; fallback device to cpu.")
        device = "cpu"

    mixed_precision = str(usr_args.get("mixed_precision") or cfg.get("mixed_precision", "bf16"))
    model_dtype = _mixed_precision_to_model_dtype(mixed_precision)

    dataset_stats_path = _resolve_dataset_stats_path(
        dataset_stats_path=usr_args.get("dataset_stats_path"),
    )

    action_horizon = _parse_optional_int(usr_args.get("action_horizon"))
    if action_horizon is None:
        eval_horizon = _parse_optional_int(cfg.EVALUATION.get("action_horizon"))
        action_horizon = eval_horizon if eval_horizon is not None else int(cfg.data.train.num_frames) - 1
    if action_horizon <= 0:
        raise ValueError(f"`action_horizon` must be positive, got {action_horizon}")

    replan_steps = _parse_optional_int(usr_args.get("replan_steps"))
    if replan_steps is None:
        replan_steps = int(cfg.EVALUATION.get("replan_steps", 8))

    num_inference_steps = _parse_optional_int(usr_args.get("num_inference_steps"))
    if num_inference_steps is None:
        num_inference_steps = int(cfg.EVALUATION.get("num_inference_steps", cfg.eval_num_inference_steps))

    sigma_shift = _parse_optional_float(usr_args.get("sigma_shift"))
    if sigma_shift is None:
        sigma_shift = _parse_optional_float(cfg.EVALUATION.get("sigma_shift"))

    seed = _parse_optional_int(usr_args.get("seed"))
    text_cfg_scale = float(usr_args.get("text_cfg_scale", cfg.EVALUATION.get("text_cfg_scale", 1.0)))
    negative_prompt = str(usr_args.get("negative_prompt", cfg.EVALUATION.get("negative_prompt", "")))
    rand_device = str(usr_args.get("rand_device", cfg.EVALUATION.get("rand_device", "cpu")))
    tiled = _parse_bool(usr_args.get("tiled", cfg.EVALUATION.get("tiled", False)))
    timing_enabled = _parse_bool(
        usr_args.get("timing_enabled", cfg.EVALUATION.get("timing_enabled", False))
    )

    policy = WorldActionRobotWinPolicy(
        model_cfg=cfg.model,
        processor_cfg=cfg.data.train.processor,
        checkpoint_path=str(checkpoint_path),
        dataset_stats_path=dataset_stats_path,
        device=device,
        model_dtype=model_dtype,
        action_horizon=action_horizon,
        replan_steps=replan_steps,
        num_inference_steps=num_inference_steps,
        sigma_shift=sigma_shift,
        seed=seed,
        text_cfg_scale=text_cfg_scale,
        negative_prompt=negative_prompt,
        rand_device=rand_device,
        tiled=tiled,
        timing_enabled=timing_enabled,
        num_video_frames=(int(cfg.data.train.num_frames) - 1) // int(cfg.data.train.action_video_freq_ratio) + 1,
    )
    return policy


def eval(TASK_ENV, model, observation: Optional[Dict[str, Any]]):
    obs = encode_obs(observation)
    model.step(TASK_ENV, obs)


def reset_model(model):
    model.reset()
