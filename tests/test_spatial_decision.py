"""Numerical, lifecycle and replay oracles for isolated spatial decisions."""

import copy
import os
from pathlib import Path
import random
import subprocess

import numpy as np
import pytest
import torch
from torch import nn
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from fastwam.models.wan22.yrc_spatial_decision import SpatialDecision, restore_private, upgrade_spatial_decision
from fastwam.models.wan22.yrc_fastwam_spatial_decision import (
    FastWAMPositionDecision, FastWAMStrategyDecision, FastWAMCounterfactualDecision,
    capture_rng, restore_rng,
)
from fastwam.models.wan22.yrc_fastwam_vggt_mot_dit_perceiver_future_as_copy_grid_middle import FastWAMFutureASCopyGridMiddle
from test_as_copy_head_moe import preserve, data
from test_as_copy_layer_alpha import layout
from test_spatial_readout import joint, cached

ROOT = Path(__file__).resolve().parents[1]
CLASSES = {"position": FastWAMPositionDecision, "strategy": FastWAMStrategyDecision,
           "counterfactual": FastWAMCounterfactualDecision}


def tiny(mode, **kwargs):
    mot = preserve()
    upgrade_spatial_decision(mot, mode=mode, **kwargs)
    layout(mot)
    return mot


def model(mode, **kwargs):
    obj = object.__new__(CLASSES[mode])
    nn.Module.__init__(obj)
    obj.device, obj.torch_dtype = torch.device("cpu"), torch.float32
    obj.mot = tiny(mode, **kwargs)
    obj.dit = obj.mot
    obj.spatial_perceiver, obj.proprio_encoder = nn.LayerNorm(8), None
    obj._decision_calls = 0
    obj.decision_metrics_every = obj.decision_cf_every = 2
    obj.decision_cf_weight, obj.decision_cf_temperature = .01, .1
    return obj


def features():
    torch.manual_seed(12)
    return dict(native=torch.rand(2, 3, 2, 4), head=torch.rand(2, 3, 2, 4),
                shared=torch.tensor([[True, True, False, False], [False] * 4]),
                q=torch.randn(2, 3, 2, 4), ks=torch.randn(2, 3, 4, 4),
                vv=torch.randn(2, 3, 4, 4), vs=torch.randn(2, 3, 4, 4))


@pytest.mark.parametrize("mode", CLASSES)
def test_private_mass_fallback_and_gradients(mode):
    module = SpatialDecision(4, (2, 2), mode=mode)
    inputs = features()
    output, details = module(**inputs)
    native = inputs["native"] / inputs["native"].sum(-1, keepdim=True)
    torch.testing.assert_close(output[..., 0, 2:], native[..., 0, 2:])
    torch.testing.assert_close(output[..., 1, :], native[..., 1, :])
    torch.testing.assert_close(output.sum(-1), torch.ones_like(output.sum(-1)))
    (output @ inputs["vs"]).square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    inputs["head"].zero_()
    # With no video source, both guided experts fall back to native.
    output, _ = module(**inputs, forced=1 if mode != "position" else None)
    torch.testing.assert_close(output, native)


def test_position_can_select_different_modalities_at_different_positions():
    module = SpatialDecision(4, (2, 2), mode="position")
    inputs = features()
    inputs["shared"][:] = True
    inputs["native"][:] = torch.tensor([.1, .7, .1, .1])
    inputs["head"][:] = torch.tensor([.7, .1, .1, .1])
    with torch.no_grad():
        # Select whichever modality has the higher probability at each position.
        module.evidence.weight.copy_(torch.tensor([[-20., 20.]]))
        module.evidence.bias.zero_()
    output, details = module(**inputs)
    assert (details["gate"][..., 0] > .99).all()
    assert (details["gate"][..., 1] < .01).all()
    assert (output[..., :2] > .43).all()
    assert (output[..., 2:] < .07).all()


def test_strategy_experts_and_transport_independent_oracle():
    module = SpatialDecision(4, (2, 2), mode="strategy")
    inputs = features()
    output, details = module(**inputs)
    ps = inputs["native"] / inputs["native"].sum(-1, keepdim=True)
    pv = inputs["head"] * inputs["shared"]
    pv = pv / pv.sum(-1, keepdim=True).clamp_min(1e-30)
    transport = details["transport"]
    moved = torch.zeros_like(pv)
    for b in range(2):
        for h in range(3):
            for a in range(2):
                for source in range(4):
                    row = transport[b, h, source] * inputs["shared"][a]
                    if row.sum() > 0:
                        moved[b, h, a] += pv[b, h, a, source] * row / row.sum()
    expected_transport = restore_private(ps, moved, inputs["shared"])
    torch.testing.assert_close(details["experts"][..., 2, :], expected_transport)
    torch.testing.assert_close(output, (details["gates"].unsqueeze(-1) * details["experts"]).sum(-2))
    mass = inputs["native"].sum(-1, keepdim=True)
    torch.testing.assert_close(details["expert_reads"].sum(-2), (output @ inputs["vs"]) * mass)
    for i in range(3):
        forced, _ = module(**inputs, forced=i)
        torch.testing.assert_close(forced, details["experts"][..., i, :])


@pytest.mark.parametrize("mode", CLASSES)
def test_real_mot_cache_recorder_and_checkpointed_backward(mode):
    mot = tiny(mode).eval()
    values = data()
    for _ in range(2):
        torch.testing.assert_close(cached(mot, values), joint(mot, values)["action"], atol=2e-6, rtol=1e-5)
        values[0]["action"] += .1
    q, k, v = [torch.randn(2, 16, 8, requires_grad=True) for _ in range(3)]
    mask = values[-1].clone()
    mask[14:, 0] = False  # spatial position zero remains private/visible
    mot.enable_record([0])
    output = mot._mixed_attention(q, k, v, mask)
    info = mot.get_and_reset_attention_weights()[0]
    weights = info["attn_weights"]
    vh = v.unflatten(-1, (4, 2)).transpose(1, 2)
    torch.testing.assert_close(output, (weights @ vh).transpose(1, 2).flatten(2), atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights.sum(-1)))
    torch.testing.assert_close(weights[..., 14:, 6], info["as_refinement_native"][..., 0])
    assert weights[..., 14:, 10:14].count_nonzero() == 0
    mot.disable_record()
    mot.train()
    mot.mot_checkpoint_mixed_attn = True
    for expert in mot.mixtures.values():
        expert.use_gradient_checkpointing = True
    for _ in range(2):
        mot.zero_grad()
        mot.reset_refinement()
        layout(mot)
        joint(mot, values)["action"].square().mean().backward()
        for module in mot.as_refiners:
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in module.parameters())
    assert mot._decision_shared is None


@pytest.mark.parametrize("mode", CLASSES)
def test_bf16_empty_and_masked_spatial(mode):
    mot = tiny(mode).to(torch.bfloat16)
    q, k, v = [torch.randn(2, 16, 8, dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    mask = data()[-1]
    mask[14, :4] = mask[14, 6:10] = False
    mask[15, :4] = False
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = mot._mixed_attention(q, k, v, mask)
    output.float().square().mean().backward()
    assert torch.isfinite(output).all()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in mot.as_refiners[0].parameters())


@pytest.mark.parametrize("mode", CLASSES)
def test_checkpoint_and_warm_start(mode, tmp_path):
    obj = model(mode)
    obj.mot.as_refiners[0].training_calls.fill_(7)
    path = tmp_path / "same.pt"
    obj.save_checkpoint(path, step=4)
    other = model(mode)
    other.load_checkpoint(path)
    assert other._decision_calls == 7
    layout(other.mot)
    torch.testing.assert_close(joint(obj.mot, data())["action"], joint(other.mot, data())["action"])
    with pytest.raises(ValueError):
        model("strategy" if mode == "position" else "position").load_checkpoint(path)
    with pytest.raises(ValueError, match="settings mismatch"):
        model(mode, copy_init=.8).load_checkpoint(path)
    source = tmp_path / "checkpoints/weights/preserve.pt"
    source.parent.mkdir(parents=True)
    base = preserve()
    torch.save({"mot": base.state_dict(), "spatial_perceiver": obj.spatial_perceiver.state_dict()}, source)
    OmegaConf.save(OmegaConf.create({"model": {
        "_target_": "fastwam.runtime.create_yrc_fastwam_vggt_mot_dit_perceiver_future_as_copy_grid_middle",
        "as_copy_middle_layers": [0, 1, 2], "as_copy_scale": 1,
        "as_copy_video_grid_hw": [3, 2], "as_copy_head_grid_hw": [2, 2],
        "as_copy_omega_grid_hw": [4, 4], "as_copy_grid_output_hw": [2, 2],
    }}), tmp_path / "config.yaml")
    other.warm_start_preserve_mass(str(source))
    assert other._decision_calls == 0
    for key, value in base.state_dict().items():
        torch.testing.assert_close(other.mot.state_dict()[key], value)


def test_cf_rng_replay_gradient_isolation_cadence_and_cleanup(monkeypatch):
    obj = model("counterfactual")
    obj.decision_cf_every = 1
    obj.mot.mot_checkpoint_mixed_attn = True
    draws, modes = [], []
    def loss(self, sample, tiled=False):
        draws.append((torch.rand(3), random.random(), np.random.rand()))
        mode = self.mot._decision_forced
        modes.append(mode)
        layout(self.mot)
        result = joint(self.mot, data())["action"].square().mean()
        return result, {"loss_action": [3., 1., 2.][mode] if mode is not None else 2.}
    monkeypatch.setattr(FastWAMFutureASCopyGridMiddle, "training_loss", loss)
    state = capture_rng()
    total, metrics = obj.training_loss(None)
    final_state = capture_rng()
    assert modes == [0, 1, 2, None]
    for draw in draws:
        torch.testing.assert_close(draw[0], draws[0][0])
        assert draw[1:] == draws[0][1:]
    assert metrics["metric_decision_cf_target_copy"] > .99
    assert obj.mot._decision_forced is None and not obj.mot._decision_router_inputs
    total.backward()
    assert all(module.router.weight.grad.abs().sum() > 0 for module in obj.mot.as_refiners)
    restore_rng(state)
    obj2 = model("counterfactual")  # constructor consumes random state, reset it again
    restore_rng(state)
    obj2.mot._decision_forced = None
    obj2._decision_base_loss(None)
    reference = capture_rng()
    assert torch.equal(final_state[2], reference[2])
    assert final_state[0] == reference[0]
    modes.clear()
    obj.decision_cf_every = 3
    obj.training_loss(None)
    assert modes == [None]
    # Auxiliary gradient reaches router parameters only, not stored features/transport.
    obj.zero_grad()
    obj.mot._decision_router_inputs = {0: torch.randn(2, 4, 2, 6, requires_grad=True)}
    x = obj.mot._decision_router_inputs[0]
    obj._router_auxiliary(torch.tensor([0., 1., 0.])).backward()
    assert x.grad is None and obj.mot.as_refiners[0].transport.video_map.weight.grad is None


def test_counterfactual_failure_restores_rng_and_forced_mode(monkeypatch):
    obj = model("counterfactual")
    obj.decision_cf_every = 1
    def fail(self, sample, tiled=False):
        torch.rand(10)
        raise RuntimeError("teacher failure")
    monkeypatch.setattr(FastWAMFutureASCopyGridMiddle, "training_loss", fail)
    before = torch.get_rng_state()
    with pytest.raises(RuntimeError, match="teacher failure"):
        obj.training_loss(None)
    assert torch.equal(before, torch.get_rng_state())
    assert obj.mot._decision_forced is None and obj.mot._as_copy_layout is None


@pytest.mark.parametrize("mode", CLASSES)
@pytest.mark.parametrize("config_name", ["train", "sim_robotwin"])
def test_config_factory_and_launcher(mode, config_name, monkeypatch, tmp_path):
    seen = {}
    def build(cls, **kwargs):
        seen.update(kwargs)
        return "built"
    monkeypatch.setattr(CLASSES[mode], "from_wan22_pretrained", classmethod(build))
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        cfg = compose(config_name, overrides=[f"task=robotwin_uncond_3cam_384_1e-4_select_yrc_spatial_{mode}"])
    assert instantiate(cfg.model, device="cpu") == "built"
    assert seen["decision_copy_init"] == .9 and seen["decision_cf_every"] == 20
    result = subprocess.run(["bash", str(ROOT / "scripts/train_spatial_decision.sh"), mode, "8", "43",
                             "model.decision_copy_init=0.8"], cwd=tmp_path,
                            env={**os.environ, "SPATIAL_DECISION_DRY_RUN": "1"},
                            capture_output=True, text=True, check=True)
    assert f"spatial_{mode}" in result.stdout and "seed=43" in result.stdout
    assert "model.decision_copy_init=0.8" in result.stdout


@pytest.mark.parametrize("kwargs", [{"rank": 0}, {"rank": True}, {"copy_init": 1},
                                   {"copy_init": float("nan")}, {"radius": 0}])
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        SpatialDecision(4, (2, 2), mode="strategy", **kwargs)


def test_two_expert_ablation():
    module = SpatialDecision(4, (2, 2), mode="strategy", transport_enabled=False)
    output, details = module(**features())
    assert details["gates"].shape[-1] == 2 and "transport" not in details
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("mode", CLASSES)
def test_factory_training_diagnostics_and_infer_cleanup(mode, monkeypatch):
    def build(cls, **kwargs):
        obj = object.__new__(cls)
        nn.Module.__init__(obj)
        obj.mot = preserve()
        obj.dit = obj.mot
        obj.device = torch.device("cpu")
        return obj
    monkeypatch.setattr(FastWAMFutureASCopyGridMiddle, "from_wan22_pretrained", classmethod(build))
    obj = CLASSES[mode].from_wan22_pretrained(decision_metrics_every=2)
    assert obj.dit is obj.mot
    assert all(id(p) in {id(x) for x in obj.dit.parameters()} for p in obj.mot.as_refiners.parameters())
    def loss(self, sample, tiled=False):
        layout(self.mot)
        return joint(self.mot, data())["action"].square().mean(), {"loss_action": 1.}
    monkeypatch.setattr(FastWAMFutureASCopyGridMiddle, "training_loss", loss)
    for i in range(2):
        value, metrics = obj.training_loss(None)
        value.backward()
        assert bool(obj.mot._as_refinement_metrics) == (i == 1)
        assert not any("/layer_" in name for name in metrics)
    def fail(self, *args, **kwargs):
        layout(self.mot)
        self.mot._decision_router_inputs[0] = torch.ones(1)
        raise RuntimeError("inference failure")
    monkeypatch.setattr(FastWAMFutureASCopyGridMiddle, "infer_action", fail)
    with pytest.raises(RuntimeError, match="inference failure"):
        obj.infer_action()
    assert obj.mot._as_copy_layout is None and not obj.mot._decision_router_inputs


@pytest.mark.parametrize("mode", CLASSES)
def test_future_video_training_and_first_frame_cache(mode):
    mot = tiny(mode).eval()
    values = data()
    expected = cached(mot, values)
    tokens, freqs, mods, _ = copy.deepcopy(values)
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
    torch.testing.assert_close(joint(mot, (tokens, freqs, mods, mask))["action"], expected, atol=2e-6, rtol=1e-5)


def test_initial_position_matches_dynamic_alpha_and_strategy_native_can_win():
    inputs = features()
    inputs["shared"][:] = True
    module = SpatialDecision(4, (2, 2), mode="position", copy_init=.9)
    ps = inputs["native"] / inputs["native"].sum(-1, keepdim=True)
    pv = inputs["head"] / inputs["head"].sum(-1, keepdim=True)
    torch.testing.assert_close(module(**inputs)[0], .1 * ps + .9 * pv)
    module = SpatialDecision(4, (2, 2), mode="strategy")
    inputs["native"][:] = torch.tensor([.001, .997, .001, .001])
    inputs["head"][:] = torch.tensor([.997, .001, .001, .001])
    with torch.no_grad():
        module.router.bias.copy_(torch.tensor([30., -30., -30.]))
    result, _ = module(**inputs)
    assert (result[..., 1] > .99).all()
