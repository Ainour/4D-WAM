"""Layer-alpha math, real cached MoT loops, lifecycle and checkpoint contracts."""

import copy
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest
import torch
from torch import nn
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from fastwam.models.wan22.yrc_action_spatial_attn_middle_copy import (
    upgrade_mot_to_action_spatial_middle_copy,
)
from fastwam.models.wan22.yrc_action_spatial_layer_alpha import (
    blend_spatial_weights, upgrade_to_layer_alpha,
)
from fastwam.models.wan22.yrc_fastwam_as_copy_layer_alpha import FastWAMASCopyLayerAlpha
from fastwam.models.wan22.yrc_fastwam_vggt_mot_dit_perceiver_future_as_copy_grid_middle import (
    FastWAMFutureASCopyGridMiddle,
)
from test_spatial_readout import plain, inputs, joint, cached

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "robotwin_uncond_3cam_384_1e-4_select_yrc_"


def layout(mot, video=6, future=4):
    mot.set_as_copy_layout(
        video_len=video, spatial_curr_len=4, spatial_future_len=future,
        action_len=2, first_frame_len=6, latent_to_patch=None,
    )
    mot.set_vis_cache_meta(video_seq_len=video, spatial_seq_len=4 + future)


def tiny(alpha=0.9):
    mot = plain()
    upgrade_mot_to_action_spatial_middle_copy(
        mot, middle_layers=range(3), video_grid_hw=(3, 2),
        head_grid_hw=(2, 2), omega_grid_hw=(4, 4),
    )
    upgrade_to_layer_alpha(mot, alpha_init=alpha)
    layout(mot)
    return mot


@pytest.mark.parametrize("alpha", [0.0, 0.5, 0.9, 1.0])
def test_blend_mass_endpoints_and_missing_head(alpha):
    native, head = torch.rand(2, 2, 3, 4), torch.rand(2, 2, 3, 4)
    native[0, 0, 0] = 0
    head[1, 1, 1] = 0
    effective, matched = blend_spatial_weights(native, head, torch.tensor(alpha))
    torch.testing.assert_close(effective.sum(-1), native.sum(-1))
    torch.testing.assert_close(effective[1, 1, 1], native[1, 1, 1])
    assert effective.min() >= 0 and torch.isfinite(effective).all()
    if alpha == 0:
        torch.testing.assert_close(effective, native)
    if alpha == 1:
        torch.testing.assert_close(effective, matched)


def test_explicit_attention_oracle_and_all_gradients():
    torch.manual_seed(72)
    mot = tiny().train()
    q, k, v = [torch.randn(1, 16, 8, requires_grad=True) for _ in range(3)]
    mask = inputs()[-1]
    qh, kh, vh = [x.view(1, 16, 2, 4).transpose(1, 2) for x in (q, k, v)]
    weights = ((qh @ kh.transpose(-1, -2)) / 2).masked_fill(~mask, -torch.inf).softmax(-1)
    oracle = weights.clone()
    s, h = weights[..., -2:, 6:10], weights[..., -2:, :4]
    a = mot.as_alpha_logits[1].sigmoid()
    oracle[..., -2:, 6:10] = (1 - a) * s + a * h / h.sum(-1, keepdim=True) * s.sum(-1, keepdim=True)
    expected = (oracle @ vh).transpose(1, 2).reshape(1, 16, 8)
    actual = mot._mixed_attention(q, k, v, mask, layer_idx=1)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    params = (q, k, v, mot.as_alpha_logits)
    actual_grad = torch.autograd.grad(actual.square().sum(), params, retain_graph=True)
    oracle_grad = torch.autograd.grad(expected.square().sum(), params)
    for got, wanted in zip(actual_grad, oracle_grad):
        torch.testing.assert_close(got, wanted, atol=2e-5, rtol=2e-4)
    assert actual_grad[-1][1].abs() > 0


def test_real_joint_cached_replan_future_mask_and_recorder():
    mot = tiny().eval()
    data = inputs()
    expected = joint(mot, data)["action"]
    torch.testing.assert_close(cached(mot, data), expected, atol=1e-6, rtol=1e-5)
    data[0]["action"] += 0.2
    torch.testing.assert_close(cached(mot, data), joint(mot, data)["action"], atol=1e-6, rtol=1e-5)
    # Actual action-only inference drops future spatial tokens.
    full = joint(mot, data)["action"]
    tokens, freqs, mods, mask = copy.deepcopy(data)
    tokens["spatial"], freqs["spatial"] = tokens["spatial"][:, :4], freqs["spatial"][:4]
    ids = list(range(10)) + [14, 15]
    mask = mask[ids][:, ids]
    layout(mot, future=0)
    torch.testing.assert_close(
        cached(mot, (tokens, freqs, mods, mask)), full, atol=1e-6, rtol=1e-5,
    )
    mot.enable_record([0, 1, 2])
    cached(mot, (tokens, freqs, mods, mask))
    records = mot.get_and_reset_attention_weights()
    active = [r for r in records if "as_alpha" in r]
    assert len(active) == 3
    for r in active:
        torch.testing.assert_close(r["as_alpha_native_spatial"].sum(-1), r["as_alpha_effective_spatial"].sum(-1))
        torch.testing.assert_close(r["attn_weights"][..., 6:10], r["as_alpha_effective_spatial"])
        torch.testing.assert_close(r["attn_weights"].sum(-1), torch.ones_like(r["attn_weights"].sum(-1)))
        assert r["attention_semantics"] == "layer_alpha_effective_weights"
    assert len(mot._as_alpha_metrics) == 3 * 11
    mot.reset_layer_alpha()
    assert mot._as_copy_layout is None and not mot._as_alpha_metrics
    with pytest.raises(ValueError, match="layout"):
        joint(mot, data)


def test_bfloat16_backward_and_optimizer_include_alpha():
    mot = tiny().to(torch.bfloat16).train()
    optimizer = torch.optim.AdamW(mot.parameters(), lr=0.01)
    q, k, v = [torch.randn(2, 16, 8, dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    before = mot.as_alpha_logits.detach().clone()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = mot._mixed_attention(q, k, v, inputs()[-1], layer_idx=0)
        loss = output.float().square().mean()
    loss.backward()
    assert mot.as_alpha_logits.grad[0].abs() > 0
    assert torch.isfinite(mot.as_alpha_logits.grad).all()
    optimizer.step()
    assert not torch.equal(before, mot.as_alpha_logits)


def test_full_video_training_matches_current_frame_cache():
    mot = tiny().eval()
    data = inputs()
    expected = cached(mot, data)
    tokens, freqs, mods, _ = copy.deepcopy(data)
    tokens["video"] = torch.cat((tokens["video"], torch.randn(2, 6, 12)), dim=1)
    freqs["video"] = torch.cat((freqs["video"], freqs["video"]), dim=0)
    mask = torch.zeros(22, 22, dtype=torch.bool)
    mask[:12, :12] = True
    mask[:6, 6:12] = False
    mask[12:16, 12:16] = True
    mask[16:20, :20] = True
    mask[20:, :6] = True
    mask[20:, 12:16] = True
    mask[20:, 20:] = True
    layout(mot, video=12)
    torch.testing.assert_close(
        joint(mot, (tokens, freqs, mods, mask))["action"], expected,
        rtol=1e-5, atol=1e-6,
    )


def test_checkpointed_backward_and_masked_spatial_keys():
    mot = tiny().train()
    mot.mot_checkpoint_mixed_attn = True
    for expert in mot.mixtures.values():
        expert.use_gradient_checkpointing = True
    data = inputs()
    data[-1][14:, 7] = False
    joint(mot, data)["action"].square().mean().backward()
    assert torch.isfinite(mot.as_alpha_logits.grad).all()
    assert (mot.as_alpha_logits.grad.abs() > 0).all()
    mot.eval().enable_record([0, 1, 2])
    cached(mot, data)
    for record in mot.get_and_reset_attention_weights():
        if "as_alpha" in record:
            assert torch.count_nonzero(record["as_alpha_effective_spatial"][..., 1]) == 0


def model():
    obj = object.__new__(FastWAMASCopyLayerAlpha)
    nn.Module.__init__(obj)
    obj.device, obj.torch_dtype = torch.device("cpu"), torch.float32
    obj.mot = tiny()
    obj.dit = obj.mot
    obj.spatial_perceiver, obj.proprio_encoder = nn.LayerNorm(8), None
    return obj


def test_checkpoint_exact_resume_reject_legacy_and_shape_mismatch(tmp_path):
    original = model()
    optimizer = torch.optim.AdamW(original.parameters())
    sum(p.square().sum() for p in original.parameters()).backward()
    optimizer.step()
    ckpt = tmp_path / "weights.pt"
    original.save_checkpoint(ckpt, optimizer, step=123)
    restored = model()
    restored_optimizer = torch.optim.AdamW(restored.parameters())
    payload = restored.load_checkpoint(ckpt, restored_optimizer)
    assert payload["step"] == 123 and restored_optimizer.state
    for name, tensor in original.mot.state_dict().items():
        torch.testing.assert_close(restored.mot.state_dict()[name], tensor)
    with pytest.raises(ValueError, match="mismatch"):
        tiny(0.5).load_state_dict(original.mot.state_dict())
    legacy = copy.deepcopy(payload)
    legacy["mot"] = {k: v for k, v in legacy["mot"].items() if not k.startswith("as_alpha_")}
    with pytest.raises(ValueError, match="exactly"):
        restored._load_payload(legacy)
    restored._load_payload(legacy, warm_start=True)
    legacy["spatial_perceiver"] = {"latents": torch.zeros(80, 8)}
    with pytest.raises(ValueError, match="spatial_perceiver"):
        restored._load_payload(legacy, warm_start=True)


def test_model_lifecycle_keeps_loss_and_resets_after_failure(monkeypatch):
    obj = model()
    def loss(self, sample, tiled=False):
        assert self.mot._as_copy_layout is None
        self.mot._as_alpha_metrics["layer0"] = torch.tensor(0.9)
        return torch.tensor(3.0), {"old": 2.0}
    monkeypatch.setattr(FastWAMFutureASCopyGridMiddle, "training_loss", loss)
    value, metrics = obj.training_loss({})
    assert value == 3 and metrics == {"old": 2.0, "layer0": pytest.approx(0.9)}
    def fail(self, *args, **kwargs):
        layout(self.mot)
        raise RuntimeError("deliberate inference failure")
    monkeypatch.setattr(FastWAMFutureASCopyGridMiddle, "infer_action", fail)
    with pytest.raises(RuntimeError):
        obj.infer_action()
    assert obj.mot._as_copy_layout is None


@pytest.mark.parametrize("config_name", ["train", "sim_robotwin"])
def test_hydra_factory_and_unchanged_loss(monkeypatch, config_name):
    seen = {}
    def factory(cls, **kwargs):
        seen.update(kwargs)
        return "captured"
    monkeypatch.setattr(FastWAMASCopyLayerAlpha, "from_wan22_pretrained", classmethod(factory))
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        cfg = compose(config_name, overrides=[f"task={PREFIX}as_copy_layer_alpha"])
        half = compose(config_name, overrides=[f"task={PREFIX}as_copy_fixed_alpha_half"])
        base = compose(config_name, overrides=[f"task={PREFIX}mot_dit_perceiver_future_as_copy_grid_all_preserve_mass"])
    assert instantiate(cfg.model, device="cpu") == "captured"
    assert seen["as_alpha_init"] == 0.9 and list(seen["as_copy_middle_layers"]) == list(range(30))
    assert seen["loss_lambda_spatial_future_diversity"] == 0
    assert seen["loss_lambda_spatial_diversity"] == 0.1
    assert cfg.model.loss == base.model.loss == half.model.loss
    half_dict, base_dict = [OmegaConf.to_container(c, resolve=False) for c in (half, base)]
    half_dict["model"]["as_copy_scale"] = 1.0
    assert half_dict == base_dict


def test_invalid_alpha_settings():
    for value in (0, 1, -1, float("nan")):
        with pytest.raises(ValueError):
            tiny(value)


def test_launchers_dry_run_compose_without_loading_weights(tmp_path):
    import yaml
    checkpoint = tmp_path / "run/checkpoints/weights/step_118005.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"dry-run only")
    run = checkpoint.parents[2]
    (run / "config.yaml").write_text(yaml.safe_dump({"model": {
        "_target_": "fastwam.runtime.create_yrc_fastwam_vggt_mot_dit_perceiver_future_as_copy_grid_middle",
        "as_copy_scale": 1.0, "as_copy_middle_layers": list(range(30)),
    }}))
    (run / "dataset_stats.json").write_text("{}")
    command = [sys.executable, str(ROOT / "scripts/eval_preserve_alpha.py"),
               "--mode", "sweep", "--checkpoint", str(checkpoint), "--tag", "test", "--gpu", "3", "--dry-run"]
    result = subprocess.run(command, check=True, capture_output=True, text=True, cwd=tmp_path)
    commands = [shlex.split(line) for line in result.stdout.splitlines()]
    assert len(commands) == 30
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        for command in (commands[0], commands[10], commands[20]):
            cfg = compose("sim_robotwin", overrides=command[3:])
            assert cfg.EVALUATION.num_inference_steps == 10 and cfg.seed == 43
            assert cfg.gpu_id == 3 and cfg.EVALUATION.dataset_stats_path == str(run / "dataset_stats.json")
            assert cfg.EVALUATION.task_config == "demo_clean"
    for mode in ("preserve", "grid_control", "fixed_half", "layer"):
        result = subprocess.run(
            ["bash", str(ROOT / "scripts/train_preserve_alpha.sh"), mode, "8", "43"],
            env=dict(os.environ, PRESERVE_ALPHA_DRY_RUN="1"),
            check=True, capture_output=True, text=True, cwd=tmp_path,
        )
        with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
            cfg = compose("train", overrides=shlex.split(result.stdout)[3:])
        assert cfg.seed == 43 and cfg.batch_size == 4 and cfg.num_epochs == 5
